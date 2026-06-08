"""
evaluate_pruned.py
──────────────────────────────────────────────────────────────────────────────
Load every pruned model produced by structured_pruning.py and compare the
methods against each other (and the unpruned baseline) on the MNIST test set.

Each checkpoint in ./saved_models/Pruned_<method>_<NNN>pct.pt stores:
    model_state_dict, hidden_dims, final_test_error,
    method, method_slug, sparsity, keep_count, total_weights, keep_mask, ...

We reload every model from disk, re-evaluate it on the test set (so the numbers
are reproduced independently of the pruning run), group results by method, and
plot one error-vs-sparsity curve per method.
"""

from __future__ import annotations

import os
import glob
from collections import defaultdict

import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from train import get_mnist_loaders, evaluate
from structured_pruning import load_model, plot_methods_curve, METHOD_STYLE


SAVE_DIR     = "./saved_models"
SOURCE_MODEL = f"{SAVE_DIR}/Full___512-256-128.pt"
PRUNED_GLOB  = f"{SAVE_DIR}/Pruned_*.pt"


def plot_methods_bars(
    results_by_method: dict[str, list[dict]],
    sparsities: list[float],
    baseline_error: float,
    title: str = "Test Error by Method at Each Sparsity Level",
    save_fig: str | None = None,
):
    """
    Grouped bar chart: for every sparsity level (x-axis groups) draw one bar per
    method, so the algorithms can be compared side by side at each sparsity.
    """
    import numpy as np

    methods = list(results_by_method.keys())
    n_methods = len(methods)
    n_groups = len(sparsities)

    x = np.arange(n_groups)
    width = 0.8 / max(n_methods, 1)

    fig, ax = plt.subplots(figsize=(max(11, 1.6 * n_groups), 6))

    for i, m in enumerate(methods):
        color, _ = METHOD_STYLE.get(m, (None, None))
        errs = []
        for s in sparsities:
            match = next((r for r in results_by_method[m]
                          if abs(r["sparsity"] - s) < 1e-9), None)
            errs.append(match["best_error"] * 100 if match else 0.0)
        offset = (i - (n_methods - 1) / 2) * width
        ax.bar(x + offset, errs, width, label=m, color=color, edgecolor="white", linewidth=0.4)

    ax.axhline(baseline_error * 100, color="black", linewidth=1.3,
               linestyle="--", label=f"Unpruned ({baseline_error*100:.2f}%)")

    ax.set_xlabel("Sparsity (% weights removed)", fontsize=12)
    ax.set_ylabel("Test Error (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{int(round(s*100))}%" for s in sparsities])
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=150)
        print(f"  ✓ Figure saved → {save_fig}")
    plt.show()



def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    criterion = nn.CrossEntropyLoss()
    _, test_loader = get_mnist_loaders(batch_size=1000)

    # ── Unpruned baseline ───────────────────────────────────────────────────
    print("\n" + "█"*60)
    print("  Baseline (unpruned) model")
    print("█"*60)
    full = load_model(SOURCE_MODEL, device)
    _, baseline_err = evaluate(full, test_loader, criterion, device)
    print(f"  Unpruned test error: {baseline_err*100:.2f}%")

    # ── Load + evaluate every pruned checkpoint ─────────────────────────────
    files = sorted(glob.glob(PRUNED_GLOB))
    if not files:
        print(f"\nNo pruned models found matching {PRUNED_GLOB}. "
              f"Run structured_pruning.py first.")
        return

    print("\n" + "█"*60)
    print(f"  Evaluating {len(files)} pruned checkpoints")
    print("█"*60)

    results_by_method: dict[str, list[dict]] = defaultdict(list)
    for path in files:
        ckpt = torch.load(path, map_location=device)
        method   = ckpt.get("method", "unknown")
        sparsity = ckpt.get("sparsity", float("nan"))

        model = load_model(path, device)
        _, err = evaluate(model, test_loader, criterion, device)

        results_by_method[method].append({
            "sparsity":   sparsity,
            "best_error": err,
            "stored_error": ckpt.get("final_test_error"),
            "keep_count": ckpt.get("keep_count"),
            "path":       path,
        })
        print(f"  {method:<20} sparsity {int(round(sparsity*100)):>3d}%  "
              f"|  test err {err*100:5.2f}%")

    # ── Summary table (methods as columns, sparsity as rows) ────────────────
    methods = sorted(results_by_method.keys())
    sparsities = sorted({r["sparsity"] for rs in results_by_method.values() for r in rs})

    print("\n" + "═"*78)
    header = f"  {'Sparsity':>9}"
    for m in methods:
        header += f" {m[:14]:>15}"
    print(header)
    print("═"*78)
    for s in sparsities:
        row = f"  {int(round(s*100)):>8d}%"
        for m in methods:
            match = next((r for r in results_by_method[m]
                          if abs(r["sparsity"] - s) < 1e-9), None)
            row += f" {match['best_error']*100:>14.2f}%" if match else f" {'—':>15}"
        print(row)
    print("═"*78)
    print(f"  Unpruned baseline test error: {baseline_err*100:.2f}%")

    # ── Best method at each sparsity ────────────────────────────────────────
    print("\n  Best method per sparsity level:")
    for s in sparsities:
        best_m, best_e = None, float("inf")
        for m in methods:
            match = next((r for r in results_by_method[m]
                          if abs(r["sparsity"] - s) < 1e-9), None)
            if match and match["best_error"] < best_e:
                best_m, best_e = m, match["best_error"]
        if best_m is not None:
            print(f"    {int(round(s*100)):>3d}% sparse  →  {best_m:<20} "
                  f"({best_e*100:.2f}%)")

    # ── Plot ────────────────────────────────────────────────────────────────
    print("\n" + "█"*60)
    print("  Plotting comparison")
    print("█"*60)
    plot_methods_curve(
        results_by_method, baseline_err,
        title="Pruning Methods Comparison (reloaded models, no fine-tuning)",
        save_fig="evaluation_methods_curve.png",
    )

    plot_methods_bars(
        results_by_method, sparsities, baseline_err,
        title="Test Error by Method at Each Sparsity Level (no fine-tuning)",
        save_fig="evaluation_methods_bars.png",
    )


if __name__ == "__main__":
    main()
