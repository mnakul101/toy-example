import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import os
import copy

# ─────────────────────────────────────────────
# 1. FLEXIBLE MLP
# ─────────────────────────────────────────────

class FlexibleMLP(nn.Module):
    """
    Fully connected MLP for MNIST.
    hidden_dims controls depth and width — shrink either to get subnetworks.
    """
    def __init__(
        self,
        input_dim:   int       = 784,
        hidden_dims: list[int] = [512, 256, 128],
        output_dim:  int       = 10,
        dropout_p:   float     = 0.3,
    ):
        super().__init__()
        layer_sizes = [input_dim] + hidden_dims
        layers = []
        for in_size, out_size in zip(layer_sizes[:-1], layer_sizes[1:]):
            layers += [
                nn.Linear(in_size, out_size),
                nn.ReLU(),
                nn.Dropout(p=dropout_p),
            ]
        layers.append(nn.Linear(hidden_dims[-1], output_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        return self.network(x)

    def get_linear_layers(self) -> list[nn.Linear]:
        """Return all Linear layers in order — used for weight extraction."""
        return [m for m in self.modules() if isinstance(m, nn.Linear)]


# ─────────────────────────────────────────────
# 2. WEIGHT EXTRACTION
#    Copy the first K layers of a large trained model into a smaller model.
#    The output layer is always re-initialized (different input size).
# ─────────────────────────────────────────────

def extract_subnetwork(
    source_model: FlexibleMLP,
    target_hidden_dims: list[int],
    input_dim: int = 784,
    output_dim: int = 10,
    dropout_p: float = 0.3,
) -> FlexibleMLP:
    """
    Build a new FlexibleMLP and copy weights from the first N shared layers
    of source_model.

    Layers are matched by position. If the target layer is narrower than the
    source layer, we copy the first `out_features` rows / `in_features` cols
    (a simple truncation — not pruning, but good enough for comparison).
    """
    target = FlexibleMLP(
        input_dim=input_dim,
        hidden_dims=target_hidden_dims,
        output_dim=output_dim,
        dropout_p=dropout_p,
    )

    src_layers = source_model.get_linear_layers()
    tgt_layers = target.get_linear_layers()

    # Match all hidden layers (exclude the final output layer on both sides)
    src_hidden = src_layers[:-1]
    tgt_hidden = tgt_layers[:-1]

    n_shared = min(len(src_hidden), len(tgt_hidden))

    with torch.no_grad():
        for i in range(n_shared):
            src_l = src_hidden[i]
            tgt_l = tgt_hidden[i]

            # How many rows/cols to copy (target may be narrower)
            out_rows = tgt_l.out_features
            in_cols  = tgt_l.in_features

            tgt_l.weight.copy_(src_l.weight[:out_rows, :in_cols])
            tgt_l.bias.copy_(src_l.bias[:out_rows])

    print(f"  Extracted {n_shared}/{len(tgt_hidden)} hidden layers from source model")
    return target


# ─────────────────────────────────────────────
# 3. DATA LOADING
# ─────────────────────────────────────────────

def get_mnist_loaders(batch_size: int = 64):
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    train_set = datasets.MNIST(root="./data", train=True,  download=True, transform=transform)
    test_set  = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True,  num_workers=2)
    test_loader  = DataLoader(test_set,  batch_size=batch_size, shuffle=False, num_workers=2)
    return train_loader, test_loader


# ─────────────────────────────────────────────
# 4. TRAIN / EVALUATE
# ─────────────────────────────────────────────

def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct = 0.0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss    = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * images.size(0)
        correct    += (outputs.argmax(dim=1) == labels).sum().item()
    n = len(loader.dataset)
    return total_loss / n, 1.0 - correct / n   # return loss, ERROR rate


def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss    = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            correct    += (outputs.argmax(dim=1) == labels).sum().item()
    n = len(loader.dataset)
    return total_loss / n, 1.0 - correct / n   # return loss, ERROR rate


# ─────────────────────────────────────────────
# 5. FULL TRAINING RUN — returns history dict
# ─────────────────────────────────────────────

def run_training(
    model_name:  str,
    model:       FlexibleMLP,
    epochs:      int   = 10,
    lr:          float = 1e-3,
    save_path:   str   = None,
    device:      torch.device = None,
) -> dict:
    """
    Train a model for `epochs` epochs.
    Returns a history dict with train/test loss and error per epoch.
    Optionally saves the trained model to `save_path`.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model       = model.to(device)
    criterion   = nn.CrossEntropyLoss()
    optimizer   = optim.Adam(model.parameters(), lr=lr)
    train_loader, test_loader = get_mnist_loaders()

    param_count = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*55}")
    print(f"  {model_name}  |  params: {param_count:,}")
    print(f"{'='*55}")

    history = {"train_loss": [], "train_error": [],
               "test_loss":  [], "test_error":  []}

    for epoch in range(1, epochs + 1):
        tr_loss, tr_err = train_epoch(model, train_loader, optimizer, criterion, device)
        te_loss, te_err = evaluate(model, test_loader,  criterion, device)

        history["train_loss"].append(tr_loss)
        history["train_error"].append(tr_err)
        history["test_loss"].append(te_loss)
        history["test_error"].append(te_err)

        print(f"  Epoch {epoch:>2}/{epochs}  |  "
              f"Train err: {tr_err:.4f}  |  "
              f"Test err:  {te_err:.4f}  |  "
              f"Test loss: {te_loss:.4f}")

    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "hidden_dims":      model.network[0].out_features,  # stored for reference
            "final_test_error": history["test_error"][-1],
        }, save_path)
        print(f"  ✓ Saved → {save_path}")

    return history


# ─────────────────────────────────────────────
# 6. PLOTTING
# ─────────────────────────────────────────────

def plot_test_error(histories: dict, title: str = "Test Error Across Epochs", save_fig: str = None):
    """
    histories: { "Model Name": history_dict, ... }
    Each history_dict must have a "test_error" key (list of per-epoch values).
    """
    fig, ax = plt.subplots(figsize=(9, 5))

    linestyles = ["-", "--", "-.", ":"]
    markers    = ["o", "s", "^", "D"]
    colors     = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0",
                  "#00BCD4", "#FF9800", "#E91E63", "#607D8B"]

    for i, (name, hist) in enumerate(histories.items()):
        epochs = range(1, len(hist["test_error"]) + 1)
        ax.plot(
            epochs,
            [e * 100 for e in hist["test_error"]],   # convert to %
            label=name,
            linestyle=linestyles[i % len(linestyles)],
            marker=markers[i % len(markers)],
            markersize=5,
            color=colors[i % len(colors)],
            linewidth=2,
        )

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Test Error (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(True, alpha=0.3)
    ax.set_xticks(list(epochs))
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=150)
        print(f"  ✓ Figure saved → {save_fig}")
    plt.show()


def plot_comparison_bar(results: dict, title: str, save_fig: str = None):
    """
    Bar chart comparing final test error across models.
    results: { "Model Name": final_test_error_float, ... }
    """
    names  = list(results.keys())
    errors = [v * 100 for v in results.values()]
    colors = ["#2196F3", "#FF5722", "#4CAF50", "#9C27B0",
              "#00BCD4", "#FF9800", "#E91E63", "#607D8B"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(names, errors, color=colors[:len(names)], edgecolor="white", linewidth=1.2)

    # Annotate bars with values
    for bar, val in zip(bars, errors):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.03,
            f"{val:.2f}%",
            ha="center", va="bottom", fontsize=10, fontweight="bold"
        )

    ax.set_ylabel("Final Test Error (%)", fontsize=12)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_ylim(0, max(errors) * 1.3)
    plt.xticks(rotation=20, ha="right", fontsize=9)
    plt.tight_layout()

    if save_fig:
        plt.savefig(save_fig, dpi=150)
        print(f"  ✓ Figure saved → {save_fig}")
    plt.show()


# ─────────────────────────────────────────────
# 7. MAIN EXPERIMENT
# ─────────────────────────────────────────────

if __name__ == "__main__":

    EPOCHS     = 10
    SAVE_DIR   = "./saved_models"
    DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {DEVICE}")

    # ── Model size configs ──────────────────────────────────────────────────
    MODEL_CONFIGS = {
        "Full   [512→256→128]": [512, 256, 128],
        "Medium [256→128]"    : [256, 128],
        "Small  [128]"        : [128],
        "Tiny   [64]"         : [64],
    }

    # ── PHASE 1: Train all models from scratch ──────────────────────────────
    print("\n" + "█"*55)
    print("  PHASE 1: Training all models from scratch")
    print("█"*55)

    scratch_histories = {}
    trained_models    = {}

    for name, dims in MODEL_CONFIGS.items():
        safe_name = name.strip().replace(" ", "_").replace("→", "-").replace("[","").replace("]","")
        model     = FlexibleMLP(hidden_dims=dims)
        history   = run_training(
            model_name=name,
            model=model,
            epochs=EPOCHS,
            save_path=f"{SAVE_DIR}/{safe_name}.pt",
            device=DEVICE,
        )
        scratch_histories[name] = history
        trained_models[name]    = model   # keep in memory for extraction

    # ── PHASE 2: Extract subnetworks from the full model ────────────────────
    print("\n" + "█"*55)
    print("  PHASE 2: Extracting subnetworks from Full model")
    print("█"*55)

    full_model = trained_models["Full   [512→256→128]"]

    subnetwork_configs = {
        "Extracted Medium [256→128]": [256, 128],
        "Extracted Small  [128]"    : [128],
        "Extracted Tiny   [64]"     : [64],
    }

    extracted_histories = {}
    criterion = nn.CrossEntropyLoss()
    _, test_loader = get_mnist_loaders()

    for name, dims in subnetwork_configs.items():
        print(f"\n  → Extracting: {name}")
        extracted = extract_subnetwork(
            source_model=full_model,
            target_hidden_dims=dims,
            dropout_p=0.3,
        )
        extracted = extracted.to(DEVICE)

        # Evaluate extracted model WITHOUT any fine-tuning first
        _, te_err_raw = evaluate(extracted, test_loader, criterion, DEVICE)
        print(f"    Test error (no fine-tuning): {te_err_raw*100:.2f}%")

        # Fine-tune the extracted model for a few epochs
        print(f"    Fine-tuning for {EPOCHS} epochs...")
        safe_name = name.strip().replace(" ", "_").replace("→", "-").replace("[","").replace("]","")
        history = run_training(
            model_name=name,
            model=extracted,
            epochs=EPOCHS,
            save_path=f"{SAVE_DIR}/{safe_name}.pt",
            device=DEVICE,
        )
        extracted_histories[name] = history

    # ── PHASE 3: Plot test error curves ─────────────────────────────────────
    print("\n" + "█"*55)
    print("  PHASE 3: Plotting")
    print("█"*55)

    # 3a. All scratch-trained models on one plot
    plot_test_error(
        histories=scratch_histories,
        title="Test Error — All Model Sizes (Trained from Scratch)",
        save_fig="test_error_scratch.png",
    )

    # 3b. Extracted vs. scratch — one plot per size
    size_pairs = [
        ("Medium [256→128]",     "Medium   [256→128]",     "Extracted Medium [256→128]"),
        ("Small  [128]",         "Small    [128]",          "Extracted Small  [128]"),
        ("Tiny   [64]",          "Tiny     [64]",           "Extracted Tiny   [64]"),
    ]

    for config_key, scratch_key, extracted_key in size_pairs:
        # Find the matching scratch key (strip spaces for matching)
        matching_scratch = next(
            k for k in scratch_histories if config_key.replace(" ", "") in k.replace(" ", "")
        )
        matching_extracted = next(
            k for k in extracted_histories if config_key.replace(" ", "") in k.replace(" ", "")
        )

        plot_test_error(
            histories={
                f"Scratch:   {matching_scratch}": scratch_histories[matching_scratch],
                f"Extracted: {matching_extracted}": extracted_histories[matching_extracted],
            },
            title=f"Extracted vs. Scratch — {config_key.strip()}",
            save_fig=f"comparison_{config_key.strip().replace(' ','_').replace('[','').replace(']','').replace('→','-')}.png",
        )

    # 3c. Summary bar chart — final test error for all models
    all_final_errors = {}
    for name, hist in scratch_histories.items():
        all_final_errors[f"Scratch\n{name.strip()}"] = hist["test_error"][-1]
    for name, hist in extracted_histories.items():
        all_final_errors[f"Extracted\n{name.strip()}"] = hist["test_error"][-1]

    plot_comparison_bar(
        results=all_final_errors,
        title="Final Test Error: Scratch vs. Extracted Subnetworks",
        save_fig="final_comparison_bar.png",
    )

    # ── PHASE 4: Print summary table ────────────────────────────────────────
    print("\n" + "═"*65)
    print(f"  {'Model':<40} {'Final Test Error':>15}")
    print("═"*65)
    for name, hist in scratch_histories.items():
        print(f"  {'[Scratch] ' + name.strip():<40} {hist['test_error'][-1]*100:>14.2f}%")
    print("─"*65)
    for name, hist in extracted_histories.items():
        print(f"  {'[Extracted] ' + name.strip():<40} {hist['test_error'][-1]*100:>14.2f}%")
    print("═"*65)
