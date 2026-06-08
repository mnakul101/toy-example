"""
structured_pruning.py
──────────────────────────────────────────────────────────────────────────────
Gradient-prior structured pruning of pre-trained MLPs.

Idea
----
Instead of the heuristic "keep the first K layers / first N units" extraction in
train.py, we prune *individual weights* of an already-trained network using the
gradient of the loss as an importance signal:

    1.  Load a trained model from ./saved_models.
    2.  Run a few backward passes over the training set and accumulate
        |∂L/∂w| for every weight  ->  a "gradient saliency matrix".
    3.  Normalize the saliency into a probability distribution (a *prior*):
        weights the loss is most sensitive to get the highest keep-probability.
    4.  For a target sparsity s (fraction of weights removed) we must KEEP
        k = (1 - s) * N weights. We *sample* k weights without replacement
        from the prior (Gumbel-top-k), giving one stochastic subnetwork.
    5.  Draw 100 such subnetworks per sparsity level, evaluate each on the test
        set WITHOUT any fine-tuning, and keep the best one.
    6.  Compare the best subnetwork's error across sparsity levels {80,50,30,10}%
        against the unpruned model.

Everything is reused from train.py where possible (data, eval, plotting).
"""

from __future__ import annotations

import os
import copy

import torch
import torch.nn as nn

from train import (
    FlexibleMLP,
    get_mnist_loaders,
    evaluate,
)

import matplotlib.pyplot as plt


# ─────────────────────────────────────────────
# 1. LOAD A TRAINED MODEL FROM ./saved_models
# ─────────────────────────────────────────────

def infer_hidden_dims(state_dict: dict) -> list[int]:
    """
    Reconstruct the list of hidden layer widths from a saved state_dict.

    The network is an nn.Sequential of (Linear, ReLU, Dropout) blocks followed
    by a final Linear output layer, so Linear weights live at keys
    'network.0.weight', 'network.3.weight', ... in order. The hidden dims are
    the out_features of every Linear layer except the last (output) one.
    """
    linear_keys = sorted(
        (k for k in state_dict if k.endswith(".weight")),
        key=lambda k: int(k.split(".")[1]),
    )
    out_features = [state_dict[k].shape[0] for k in linear_keys]
    return out_features[:-1]          # drop the 10-class output layer


def load_model(path: str, device: torch.device) -> FlexibleMLP:
    """Load a FlexibleMLP whose architecture is inferred from the checkpoint."""
    ckpt = torch.load(path, map_location=device)
    state_dict = ckpt["model_state_dict"]
    hidden_dims = infer_hidden_dims(state_dict)

    model = FlexibleMLP(hidden_dims=hidden_dims)
    model.load_state_dict(state_dict)
    model = model.to(device)
    print(f"  Loaded {os.path.basename(path)}  |  hidden_dims={hidden_dims}")
    return model


# ─────────────────────────────────────────────
# 2. GRADIENT SALIENCY  ->  PRIOR
# ─────────────────────────────────────────────

def compute_gradient_saliency(
    model: FlexibleMLP,
    loader,
    criterion,
    device: torch.device,
    max_batches: int | None = None,
) -> dict[int, torch.Tensor]:
    """
    Accumulate |∂L/∂w| over the data for every Linear weight tensor.

    We use eval() mode so dropout/randomness is off, and sum the absolute
    gradient across batches (summing the *signed* gradient could cancel out and
    hide important weights). The result has the same shape as each weight
    tensor and is always non-negative — a natural saliency / importance map.
    """
    model.eval()

    linear_layers = model.get_linear_layers()
    saliency = {id(l.weight): torch.zeros_like(l.weight) for l in linear_layers}

    n_batches = 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)

        model.zero_grad(set_to_none=True)
        loss = criterion(model(images), labels)
        loss.backward()

        for layer in linear_layers:
            if layer.weight.grad is not None:
                saliency[id(layer.weight)] += layer.weight.grad.abs()

        n_batches += 1
        if max_batches is not None and n_batches >= max_batches:
            break

    # Average over batches for a stable magnitude
    for key in saliency:
        saliency[key] /= max(n_batches, 1)

    # Re-key by layer index for readability and return ordered list-aligned dict
    return saliency


def build_prior(
    model: FlexibleMLP,
    saliency: dict[int, torch.Tensor],
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Flatten the per-layer saliency into one global vector and normalize it into
    a probability distribution (sums to 1). This is the *prior* over which
    weights to keep: high gradient magnitude -> high keep-probability.
    """
    flat = torch.cat([
        saliency[id(l.weight)].reshape(-1) for l in model.get_linear_layers()
    ])
    flat = flat + eps                       # avoid exactly-zero probabilities
    prior = flat / flat.sum()
    return prior


# ─────────────────────────────────────────────
# 2b. IMPORTANCE SCORES FOR THE BASELINE METHODS
#     Each returns a flat vector aligned with the prior / mask layout.
# ─────────────────────────────────────────────

def flat_weight_abs(model: FlexibleMLP) -> torch.Tensor:
    """|w| for every weight — magnitude pruning score."""
    return torch.cat([
        l.weight.detach().abs().reshape(-1) for l in model.get_linear_layers()
    ])


def flat_grad_saliency(model: FlexibleMLP, saliency: dict[int, torch.Tensor]) -> torch.Tensor:
    """|∂L/∂w| for every weight — gradient (greedy) score."""
    return torch.cat([
        saliency[id(l.weight)].reshape(-1) for l in model.get_linear_layers()
    ])


def flat_taylor(model: FlexibleMLP, saliency: dict[int, torch.Tensor]) -> torch.Tensor:
    """|w · ∂L/∂w| for every weight — SNIP / first-order Taylor score."""
    return torch.cat([
        (l.weight.detach().abs() * saliency[id(l.weight)]).reshape(-1)
        for l in model.get_linear_layers()
    ])

def flat_magnitude(model: FlexibleMLP, saliency: dict[int, torch.Tensor]) -> torch.Tensor:
    """|w| for every weight — magnitude pruning score."""
    return torch.cat([
        (l.weight.detach().abs()).reshape(-1)
        for l in model.get_linear_layers()
    ])


def to_prior(score: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Normalize a non-negative score vector into a probability distribution."""
    score = score + eps
    return score / score.sum()


# ─────────────────────────────────────────────
# 3. PRIOR-GUIDED MASK SAMPLING (Gumbel-top-k)
# ─────────────────────────────────────────────

def sample_mask(prior: torch.Tensor, keep_count: int, generator=None) -> torch.Tensor:
    """
    Sample `keep_count` weight positions WITHOUT replacement, with each position
    drawn proportionally to `prior`, using the Gumbel-top-k trick:

        key_i = log(p_i) + g_i ,   g_i ~ Gumbel(0,1)
        keep  = indices of the top-`keep_count` keys

    This is an exact, fully-vectorized way to do weighted sampling without
    replacement. Returns a flat {0,1} float mask aligned with `prior`.
    """
    log_p = torch.log(prior)
    u = torch.rand(prior.shape, device=prior.device, generator=generator)
    gumbel = -torch.log(-torch.log(u + 1e-20) + 1e-20)
    keys = log_p + gumbel

    topk_idx = torch.topk(keys, keep_count, sorted=False).indices
    mask = torch.zeros_like(prior)
    mask[topk_idx] = 1.0
    return mask


def apply_mask(model: FlexibleMLP, mask_flat: torch.Tensor) -> FlexibleMLP:
    """
    Return a deep copy of `model` whose Linear weights have been zeroed wherever
    the (flattened) mask is 0. Biases are left untouched.
    """
    pruned = copy.deepcopy(model)
    offset = 0
    with torch.no_grad():
        for layer in pruned.get_linear_layers():
            numel = layer.weight.numel()
            sub = mask_flat[offset:offset + numel].view_as(layer.weight)
            layer.weight.mul_(sub)
            offset += numel
    return pruned


# ─────────────────────────────────────────────
# 4. SPARSITY SWEEP
# ─────────────────────────────────────────────

def save_pruned_model(
    model: FlexibleMLP,
    result: dict,
    method_name: str,
    method_slug: str,
    save_dir: str,
) -> str:
    """
    Apply the best mask found by `method_name` at this sparsity level to a copy
    of `model` and save the resulting (masked) checkpoint. The format matches
    train.py so it can be reloaded with `load_model`; method + mask metadata are
    stored alongside so the evaluation script can group results.
    """
    pruned = apply_mask(model, result["best_mask"])
    sparsity_pct = int(round(result["sparsity"] * 100))
    path = os.path.join(save_dir, f"Pruned_{method_slug}_{sparsity_pct:03d}pct.pt")

    os.makedirs(save_dir, exist_ok=True)
    torch.save({
        "model_state_dict": pruned.state_dict(),
        "hidden_dims":      pruned.network[0].out_features,
        "final_test_error": result["best_error"],
        "method":           method_name,
        "method_slug":      method_slug,
        "sparsity":         result["sparsity"],
        "keep_count":       result["keep_count"],
        "total_weights":    result["total"],
        "keep_mask":        result["best_mask"].to(torch.bool).cpu(),
        "n_samples":        result["n_samples"],
    }, path)
    return path


def deterministic_mask(score: torch.Tensor, keep_count: int) -> torch.Tensor:
    """Keep the `keep_count` highest-scoring weights — a single, exact top-k."""
    mask = torch.zeros_like(score)
    if keep_count > 0:
        idx = torch.topk(score, keep_count, sorted=False).indices
        mask[idx] = 1.0
    return mask


def best_subnetwork_at_sparsity(
    method_type: str,
    model: FlexibleMLP,
    vector: torch.Tensor,
    sparsity: float,
    test_loader,
    criterion,
    device: torch.device,
    n_samples: int = 100,
    generator=None,
) -> dict:
    """
    Produce the best subnetwork at `sparsity` for one pruning method (NO
    fine-tuning).

    method_type == "stochastic":   `vector` is a keep-probability prior; draw
                                    `n_samples` masks (Gumbel-top-k) and keep the
                                    best one.
    method_type == "deterministic": `vector` is an importance score; keep the
                                    top-k weights in a single shot (n_samples=1).

    sparsity = fraction of weights removed (so we keep (1 - sparsity) * N).
    """
    total = vector.numel()
    keep_count = int(round((1.0 - sparsity) * total))
    n = n_samples if method_type == "stochastic" else 1

    best_err = float("inf")
    best_loss = float("inf")
    best_mask = None
    errors = []

    for _ in range(n):
        if method_type == "stochastic":
            mask = sample_mask(vector, keep_count, generator=generator)
        else:
            mask = deterministic_mask(vector, keep_count)

        pruned = apply_mask(model, mask).to(device)
        te_loss, te_err = evaluate(pruned, test_loader, criterion, device)
        errors.append(te_err)

        if te_err < best_err:
            best_err, best_loss = te_err, te_loss
            best_mask = mask.detach().clone()

    errors_t = torch.tensor(errors)
    return {
        "sparsity":   sparsity,
        "keep_count": keep_count,
        "total":      total,
        "best_error": best_err,
        "best_loss":  best_loss,
        "best_mask":  best_mask,
        "mean_error": errors_t.mean().item(),
        "worst_error": errors_t.max().item(),
        "n_samples":  n,
    }


# ─────────────────────────────────────────────
# 5. PLOTTING
# ─────────────────────────────────────────────

# Stable color/marker per method so figures here and in the evaluation script
# look consistent.
METHOD_STYLE = {
    "MC Gradient Prior": ("#2196F3", "o"),
    "MC Taylor Prior":   ("#673AB7", "v"),
    "MC Magnitude Prior": ("#00BCD4", "P"),
    "Random (uniform)":  ("#9E9E9E", "x"),
    "Magnitude":         ("#4CAF50", "s"),
    "Gradient (greedy)": ("#FF9800", "^"),
    "Taylor |g*w|":      ("#E91E63", "D"),
}


def plot_methods_curve(
    results_by_method: dict[str, list[dict]],
    baseline_error: float,
    title: str = "Pruning Methods — Test Error vs. Sparsity (no fine-tuning)",
    save_fig: str | None = None,
):
    """
    Overlay the best-subnetwork error curve of every method on one figure.
    `results_by_method`: { method_name: [ {sparsity, best_error, ...}, ... ] }.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    all_sparsities = set()
    for i, (name, results) in enumerate(results_by_method.items()):
        rs = sorted(results, key=lambda r: r["sparsity"])
        xs = [r["sparsity"] * 100 for r in rs]
        ys = [r["best_error"] * 100 for r in rs]
        all_sparsities.update(xs)
        color, marker = METHOD_STYLE.get(name, (None, "o"))
        ax.plot(xs, ys, marker=marker, color=color, linewidth=2,
                markersize=6, label=name)

    ax.axhline(baseline_error * 100, color="black", linewidth=1.5,
               linestyle="--", label=f"Unpruned ({baseline_error*100:.2f}%)")

    ax.set_xlabel("Sparsity (% weights removed)", fontsize=12)
    ax.set_ylabel("Test Error (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xticks(sorted(all_sparsities))
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=150)
        print(f"  ✓ Figure saved → {save_fig}")
    plt.show()


# ─────────────────────────────────────────────
# 6. MAIN EXPERIMENT
# ─────────────────────────────────────────────

if __name__ == "__main__":

    SAVE_DIR       = "./saved_models"
    SOURCE_MODEL   = f"{SAVE_DIR}/Full___512-256-128.pt"
    # 15 evenly-spaced sparsity levels from 0% to 100% weights removed.
    SPARSITY_LEVELS = [i / 14 for i in range(15)]
    N_SAMPLES      = 50
    SEED           = 0

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    generator = torch.Generator(device=device).manual_seed(SEED)
    criterion = nn.CrossEntropyLoss()

    train_loader, _ = get_mnist_loaders(batch_size=128)
    _, test_loader  = get_mnist_loaders(batch_size=1000)

    # ── Load the pre-trained source model ───────────────────────────────────
    print("\n" + "█"*60)
    print("  PHASE 1: Load pre-trained model")
    print("█"*60)
    model = load_model(SOURCE_MODEL, device)

    _, baseline_err = evaluate(model, test_loader, criterion, device)
    print(f"  Unpruned test error: {baseline_err*100:.2f}%")

    # ── Gradient saliency + importance scores ───────────────────────────────
    print("\n" + "█"*60)
    print("  PHASE 2: Gradient-of-loss saliency → importance scores")
    print("█"*60)
    saliency = compute_gradient_saliency(model, train_loader, criterion, device)

    g_abs  = flat_grad_saliency(model, saliency)   # |g|
    w_abs  = flat_weight_abs(model)                # |w|
    gw_abs = flat_taylor(model, saliency)          # |g*w|
    magnitude_prior = to_prior(w_abs)
    grad_prior    = to_prior(g_abs)
    taylor_prior  = to_prior(gw_abs)
    uniform_prior = torch.full_like(g_abs, 1.0 / g_abs.numel())
    print(f"  Scores built over {g_abs.numel():,} weights")

    # ── Method registry: (display name, file slug, type, vector) ────────────
    #   stochastic    -> vector is a keep-probability prior (best of N_SAMPLES)
    #   deterministic -> vector is an importance score (single top-k)
    methods = [
        ("MC Gradient Prior", "mc_gradprior", "stochastic",    grad_prior),
        ("MC Taylor Prior",   "mc_taylor",    "stochastic",    taylor_prior),
        ("MC Magnitude Prior", "mc_magnitude", "stochastic",    magnitude_prior),
        ("Random (uniform)",  "random",       "stochastic",    uniform_prior),
        ("Magnitude",         "magnitude",    "deterministic", w_abs),
        ("Gradient (greedy)", "grad_greedy",  "deterministic", g_abs),
        ("Taylor |g*w|",      "taylor",       "deterministic", gw_abs),
    ]

    # ── Sparsity sweep for every method ─────────────────────────────────────
    print("\n" + "█"*60)
    print(f"  PHASE 3: Pruning sweep ({len(methods)} methods × "
          f"{len(SPARSITY_LEVELS)} sparsities, N={N_SAMPLES} for stochastic)")
    print("█"*60)

    results_by_method: dict[str, list[dict]] = {}
    for name, slug, mtype, vector in methods:
        print(f"\n  ── {name} ({mtype}) ──")
        method_results = []
        for s in SPARSITY_LEVELS:
            res = best_subnetwork_at_sparsity(
                mtype, model, vector, s, test_loader, criterion, device,
                n_samples=N_SAMPLES, generator=generator,
            )
            path = save_pruned_model(model, res, name, slug, SAVE_DIR)
            print(f"    sparsity {int(s*100):>3d}%  |  keep {res['keep_count']:>7,}"
                  f"  |  best err {res['best_error']*100:5.2f}%"
                  f"  |  → {os.path.basename(path)}")
            res["best_mask"] = None          # free memory; mask already saved
            method_results.append(res)
        results_by_method[name] = method_results

    # ── Summary table ───────────────────────────────────────────────────────
    print("\n" + "═"*78)
    header = f"  {'Sparsity':>9}"
    for name, *_ in methods:
        header += f" {name[:14]:>15}"
    print(header)
    print("═"*78)
    for i, s in enumerate(SPARSITY_LEVELS):
        row = f"  {int(s*100):>8d}%"
        for name, *_ in methods:
            row += f" {results_by_method[name][i]['best_error']*100:>14.2f}%"
        print(row)
    print("═"*78)
    print(f"  Unpruned baseline test error: {baseline_err*100:.2f}%")

    # ── Plots ───────────────────────────────────────────────────────────────
    print("\n" + "█"*60)
    print("  PHASE 4: Plotting")
    print("█"*60)

    plot_methods_curve(
        results_by_method, baseline_err,
        save_fig="pruning_methods_curve.png",
    )

