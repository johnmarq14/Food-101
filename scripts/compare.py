"""Compare evaluated runs side by side (run evaluate.py on each run first).

Example
    python scripts/compare.py --runs runs/scratch_cnn runs/resnet50

Writes to results/:
    comparison.md        summary table, look-alike group analysis, top confusions
    comparison.json      the same numbers in machine-readable form
    learning_curves.png  train/val loss and accuracy per model
    per_class_f1.png     per-class test F1 for every model
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from food101.classes import SIMILAR_GROUPS  # noqa: E402
from food101.plots import plot_history, plot_per_class_f1, pretty  # noqa: E402
from food101.utils import load_json, save_json  # noqa: E402

# Keyed by run_name (falls back to the model name for older metrics files).
LABELS = {"scratch_cnn": "Scratch CNN", "resnet18": "ResNet-18 (transfer)",
          "resnet50": "ResNet-50 (transfer)", "resnet50_scratch": "ResNet-50 (random init)",
          "efficientnet_b0": "EfficientNet-B0 (transfer)"}


def load_cm(run: Path):
    with open(run / "eval" / "confusion_matrix.csv") as f:
        classes = f.readline().strip().split(",")
    return classes, np.loadtxt(run / "eval" / "confusion_matrix.csv", delimiter=",",
                               skiprows=1, dtype=int)


def group_analysis(cm, classes):
    """For each look-alike group: share of its test images confused with another
    class in the same group vs. with a class outside the group."""
    idx = {c: i for i, c in enumerate(classes)}
    rows = {}
    for g, members in SIMILAR_GROUPS.items():
        ids = [idx[m] for m in members if m in idx]
        if len(ids) < 2:
            continue
        total = cm[ids].sum()
        correct = sum(cm[i, i] for i in ids)
        within = sum(cm[i, j] for i in ids for j in ids if i != j)
        rows[g] = {
            "classes": [classes[i] for i in ids],
            "accuracy": correct / total,
            "within_group_error": within / total,
            "outside_group_error": (total - correct - within) / total,
        }
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    summary, histories, f1s, groups, confusions = {}, {}, {}, {}, {}
    classes = None
    for r in map(Path, args.runs):
        m = load_json(r / "eval" / "metrics.json")
        hist = load_json(r / "history.json")["history"]
        name = m.get("run_name", m["model"])
        label = LABELS.get(name, name)
        classes, cm = load_cm(r)
        last = hist[-1]
        summary[label] = {
            "test_accuracy": m["accuracy"],
            "test_macro_f1": m["macro_f1"],
            "test_top5_accuracy": m["top5_accuracy"],
            "parameters_millions": m["parameters"] / 1e6,
            "epochs": m["epochs_trained"],
            "best_epoch": m["best_epoch"],
            "train_minutes": m["train_minutes"],
            "final_train_acc": last["train_acc"],
            "final_val_acc": last["val_acc"],
            "inference_ms_per_image": m["inference_ms_per_image"],
        }
        histories[label] = hist
        f1s[label] = [m["per_class"][c]["f1"] for c in classes]
        groups[label] = group_analysis(cm, classes)
        pairs = [(cm[i, j], classes[i], classes[j]) for i in range(len(classes))
                 for j in range(len(classes)) if i != j and cm[i, j] > 0]
        confusions[label] = sorted(pairs, reverse=True)[:8]

    plot_history(histories, out / "learning_curves.png")
    plot_per_class_f1(classes, f1s, out / "per_class_f1.png")
    save_json({"summary": summary, "groups": groups,
               "per_class_f1": {k: dict(zip(classes, v)) for k, v in f1s.items()}},
              out / "comparison.json")

    models = list(summary)
    lines = ["# Model comparison (test set)", "",
             "| Metric | " + " | ".join(models) + " |",
             "|---|" + "---|" * len(models)]
    rows = [
        ("Test accuracy", "test_accuracy", "{:.3f}"),
        ("Test macro-F1", "test_macro_f1", "{:.3f}"),
        ("Test top-5 accuracy", "test_top5_accuracy", "{:.3f}"),
        ("Parameters (M)", "parameters_millions", "{:.2f}"),
        ("Epochs trained", "epochs", "{}"),
        ("Best epoch (val macro-F1)", "best_epoch", "{}"),
        ("Training time (min)", "train_minutes", "{:.1f}"),
        ("Final train accuracy", "final_train_acc", "{:.3f}"),
        ("Final val accuracy", "final_val_acc", "{:.3f}"),
        ("Inference (ms/image)", "inference_ms_per_image", "{:.2f}"),
    ]
    for name, key, fmt in rows:
        lines.append(f"| {name} | " + " | ".join(fmt.format(summary[m][key]) for m in models)
                     + " |")

    lines += ["", "## Look-alike groups", "",
              "Accuracy on each group's test images, and the share of them misclassified "
              "as another class in the same group (within) or outside it (outside).", "",
              "| Group | Classes | " + " | ".join(f"{m} acc / within / outside" for m in models)
              + " |", "|---|---|" + "---|" * len(models)]
    for g in groups[models[0]]:
        cells = [f"{groups[m][g]['accuracy']:.2f} / {groups[m][g]['within_group_error']:.2f} / "
                 f"{groups[m][g]['outside_group_error']:.2f}" for m in models]
        lines.append(f"| {g} | {', '.join(pretty(c) for c in groups[models[0]][g]['classes'])}"
                     f" | " + " | ".join(cells) + " |")

    lines += ["", "## Most frequent confusions (true -> predicted, number of test images)", ""]
    for m in models:
        lines.append(f"**{m}**: " + "; ".join(f"{pretty(t)} -> {pretty(p)} ({c})"
                                              for c, t, p in confusions[m]))
        lines.append("")
    (out / "comparison.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nFigures and tables written to {out}")


if __name__ == "__main__":
    main()
