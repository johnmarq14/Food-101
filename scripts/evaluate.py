"""Evaluate a trained model on the held-out test set.

Example
    python scripts/evaluate.py --run runs/scratch_cnn
    python scripts/evaluate.py --run runs/resnet50

Writes to <run>/eval/:
    metrics.json              accuracy, macro-F1, top-5 accuracy, per-class scores
    classification_report.txt per-class precision / recall / F1
    confusion_matrix.png      row-normalized confusion matrix
    confusion_matrix.csv      raw counts
    top_confusions.csv        most frequent (true -> predicted) mistakes
    predictions.csv           every test image with its prediction and confidence
    errors.png                the most confident wrong predictions
    correct.png               random correct predictions
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from food101.data import make_loader  # noqa: E402
from food101.engine import Timer, predict  # noqa: E402
from food101.models import build_model  # noqa: E402
from food101.plots import plot_confusion_matrix, plot_image_grid, pretty  # noqa: E402
from food101.utils import count_parameters, get_device, load_json, save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run folder, e.g. runs/resnet50")
    ap.add_argument("--data-dir", default="data/food20")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=None, help="debug only")
    args = ap.parse_args()

    run = Path(args.run)
    out = run / "eval"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device(args.device)
    ckpt = torch.load(run / "best.pt", map_location=device, weights_only=False)
    cfg, classes = ckpt["config"], ckpt["classes"]

    model = build_model(cfg["model"], len(classes), pretrained=False, dropout=cfg["dropout"])
    model.load_state_dict(ckpt["model"])
    model.to(device)

    loader = make_loader(args.data_dir, args.split, cfg["image_size"], 64,
                         args.num_workers, cfg["seed"], device)
    with Timer() as t:
        y, y_pred, probs, loss = predict(model, loader, device, args.max_batches)
    n = len(y)
    labels = list(range(len(classes)))

    top5 = np.argsort(-probs, axis=1)[:, :5]
    p, r, f1, support = precision_recall_fscore_support(y, y_pred, labels=labels, average=None,
                                                        zero_division=0)
    history = load_json(run / "history.json")["history"]
    metrics = {
        "model": cfg["model"],
        "run_name": cfg.get("run_name", cfg["model"]),
        "pretrained": cfg.get("pretrained", False),
        "split": args.split,
        "num_images": int(n),
        "accuracy": float(accuracy_score(y, y_pred)),
        "macro_f1": float(f1_score(y, y_pred, average="macro", labels=labels, zero_division=0)),
        "top5_accuracy": float(np.mean([y[i] in top5[i] for i in range(n)])),
        "test_loss": float(loss),
        "parameters": count_parameters(model),
        "best_epoch": ckpt["epoch"],
        "epochs_trained": len(history),
        "train_minutes": sum(h["seconds"] for h in history) / 60,
        "inference_ms_per_image": t.seconds / n * 1000,
        "per_class": {
            c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]),
                "support": int(support[i])}
            for i, c in enumerate(classes)
        },
    }
    save_json(metrics, out / "metrics.json")

    with open(out / "classification_report.txt", "w") as f:
        f.write(classification_report(y, y_pred, labels=labels, target_names=classes,
                                      digits=3, zero_division=0))

    cm = confusion_matrix(y, y_pred, labels=labels)
    np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(classes), comments="")
    title = (f"{metrics['run_name']} - {args.split} set "
             f"(acc {metrics['accuracy']:.3f}, macro-F1 {metrics['macro_f1']:.3f})")
    plot_confusion_matrix(cm, classes, out / "confusion_matrix.png", title)

    pairs = [(cm[i, j], i, j) for i in labels for j in labels if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    with open(out / "top_confusions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true_class", "predicted_class", "count", "pct_of_true_class"])
        for count, i, j in pairs[:20]:
            w.writerow([classes[i], classes[j], int(count), f"{100 * count / cm[i].sum():.1f}"])

    ds = loader.dataset
    conf = probs.max(1)
    with open(out / "predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "true_class", "predicted_class", "confidence", "correct"])
        for i in range(n):
            w.writerow([ds.samples[i][0], classes[y[i]], classes[y_pred[i]],
                        f"{conf[i]:.4f}", int(y[i] == y_pred[i])])

    wrong = np.where(y != y_pred)[0]
    wrong = wrong[np.argsort(-conf[wrong])][:16]
    plot_image_grid(
        [(ds.path(i), f"true: {pretty(classes[y[i]])}\npred: {pretty(classes[y_pred[i]])} "
                      f"({conf[i]:.0%})", False) for i in wrong],
        out / "errors.png", f"{metrics['run_name']}: most confident mistakes")
    right = np.where(y == y_pred)[0]
    rng = np.random.default_rng(0)
    right = rng.choice(right, size=min(8, len(right)), replace=False) if len(right) else []
    plot_image_grid(
        [(ds.path(i), f"{pretty(classes[y[i]])} ({conf[i]:.0%})", True) for i in right],
        out / "correct.png", f"{metrics['run_name']}: correct predictions")

    print(f"{metrics['run_name']} on {args.split} ({n} images): accuracy {metrics['accuracy']:.4f}, "
          f"macro-F1 {metrics['macro_f1']:.4f}, top-5 {metrics['top5_accuracy']:.4f}")
    print(f"Outputs in {out}")


if __name__ == "__main__":
    main()
