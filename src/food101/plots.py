"""Figures for the report."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from torchvision import transforms  # noqa: E402

COLORS = {"train": "#1f77b4", "val": "#d62728"}


def pretty(name: str) -> str:
    return name.replace("_", " ")


def plot_confusion_matrix(cm: np.ndarray, classes, path, title: str):
    """Row-normalized confusion matrix (each row sums to 100%)."""
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1) * 100
    n = len(classes)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(n), [pretty(c) for c in classes], rotation=60, ha="right", fontsize=9)
    ax.set_yticks(range(n), [pretty(c) for c in classes], fontsize=9)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title(title)
    for i in range(n):
        for j in range(n):
            v = cm_norm[i, j]
            if v >= 1:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if v > 50 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="% of true class")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


_display = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224)])


def plot_image_grid(items, path, title: str, cols: int = 4):
    """items: list of (image_path, caption, is_correct)."""
    rows = max(1, int(np.ceil(len(items) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3.3))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, (img_path, caption, ok) in zip(axes, items):
        ax.imshow(_display(Image.open(img_path).convert("RGB")))
        ax.set_title(caption, fontsize=8, color="green" if ok else "red")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(histories: dict, path):
    """Learning curves. histories: {model label: list of per-epoch dicts}.

    One column per model (loss on top, accuracy below) with shared y-axes so
    the two models can be compared directly.
    """
    n = len(histories)
    fig, axes = plt.subplots(2, n, figsize=(5 * n, 7), sharey="row", squeeze=False)
    for col, (label, hist) in enumerate(histories.items()):
        ep = [h["epoch"] for h in hist]
        ax = axes[0, col]
        ax.plot(ep, [h["train_loss"] for h in hist], color=COLORS["train"], label="train")
        ax.plot(ep, [h["val_loss"] for h in hist], color=COLORS["val"], label="validation")
        ax.set_title(f"{label}: loss")
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        ax.legend()
        ax = axes[1, col]
        ax.plot(ep, [h["train_acc"] for h in hist], color=COLORS["train"], label="train acc")
        ax.plot(ep, [h["val_acc"] for h in hist], color=COLORS["val"], label="val acc")
        ax.plot(ep, [h["val_macro_f1"] for h in hist], color=COLORS["val"], linestyle="--",
                label="val macro-F1")
        ax.set_title(f"{label}: accuracy")
        ax.set_xlabel("epoch")
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)
        ax.legend(loc="lower right")
    axes[0, 0].set_ylabel("cross-entropy loss")
    axes[1, 0].set_ylabel("score")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_per_class_f1(classes, f1_by_model: dict, path):
    """Grouped horizontal bars of per-class F1, sorted by the first model's F1 gap."""
    labels = list(f1_by_model)
    vals = np.array([f1_by_model[m] for m in labels])
    order = np.argsort(vals[-1])  # sort by the last (usually strongest) model
    y = np.arange(len(classes))
    h = 0.8 / len(labels)
    fig, ax = plt.subplots(figsize=(8, 8))
    for k, m in enumerate(labels):
        ax.barh(y + k * h - 0.4 + h / 2, vals[k][order], height=h, label=m)
    ax.set_yticks(y, [pretty(classes[i]) for i in order], fontsize=9)
    ax.set_xlabel("test F1")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title("Per-class F1 on the test set")
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
