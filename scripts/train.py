"""Train one model from a config file.

Examples
    python scripts/train.py --config configs/scratch_cnn.yaml
    python scripts/train.py --config configs/resnet50.yaml
    python scripts/train.py --config configs/resnet50.yaml --resume   # continue after interruption

Outputs go to runs/<run_name>/:
    best.pt        weights with the best validation macro-F1
    last.pt        latest checkpoint (used by --resume)
    history.json   per-epoch train/val loss, accuracy, macro-F1, learning rate, time
    config.yaml    the exact settings used
"""

import argparse
import sys
from pathlib import Path

import torch
import yaml
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

# python.org builds of Python on macOS ship without root certificates, which
# breaks downloading the pretrained weights. Use certifi's bundle if present.
try:
    import os

    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
except ImportError:
    pass

from food101.data import make_loader  # noqa: E402
from food101.engine import Timer, cosine_with_warmup, evaluate, train_one_epoch  # noqa: E402
from food101.models import (backbone_parameters, build_model, head_parameters,  # noqa: E402
                            set_backbone_trainable)
from food101.utils import (count_parameters, get_device, load_config,  # noqa: E402
                           load_json, save_json, set_seed)


def build_optimizer(model, cfg):
    if cfg["model"] == "scratch_cnn":
        groups = [{"params": model.parameters(), "lr": cfg["lr"]}]
    else:
        # Discriminative learning rates: small for the pretrained backbone,
        # larger for the new, randomly initialized head.
        groups = [
            {"params": backbone_parameters(model), "lr": cfg["backbone_lr"]},
            {"params": head_parameters(model), "lr": cfg["lr"]},
        ]
    return torch.optim.AdamW(groups, weight_decay=cfg["weight_decay"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data-dir", default="data/food20")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--device", default="auto", help="auto, cuda, mps or cpu")
    ap.add_argument("--epochs", type=int, help="override the config's epochs")
    ap.add_argument("--num-workers", type=int, help="override the config's num_workers")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    ap.add_argument("--max-batches", type=int, default=None,
                    help="debug only: stop each epoch after this many batches")
    ap.add_argument("--no-pretrained", action="store_true",
                    help="debug only: skip downloading ImageNet weights")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.num_workers is not None:
        cfg["num_workers"] = args.num_workers
    if args.no_pretrained:
        cfg["pretrained"] = False

    run_dir = Path(args.runs_dir) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg["seed"])
    device = get_device(args.device)
    print(f"Device: {device}")

    classes = load_json(Path(args.data_dir) / "split.json")["classes"]
    train_loader = make_loader(args.data_dir, "train", cfg["image_size"], cfg["batch_size"],
                               cfg["num_workers"], cfg["seed"], device)
    val_loader = make_loader(args.data_dir, "val", cfg["image_size"], cfg["batch_size"],
                             cfg["num_workers"], cfg["seed"], device)
    print(f"Train images: {len(train_loader.dataset)}, val images: {len(val_loader.dataset)}")

    model = build_model(cfg["model"], len(classes), pretrained=cfg.get("pretrained", True),
                        dropout=cfg["dropout"]).to(device)
    n_params = count_parameters(model)
    print(f"Model: {cfg['model']} ({n_params / 1e6:.2f}M parameters)")

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = len(train_loader)
    if args.max_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    scheduler = cosine_with_warmup(optimizer, cfg["warmup_epochs"] * steps_per_epoch,
                                   cfg["epochs"] * steps_per_epoch)

    history, start_epoch, best_f1 = [], 0, -1.0
    if args.resume and (run_dir / "last.pt").exists():
        ckpt = torch.load(run_dir / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        history, start_epoch, best_f1 = ckpt["history"], ckpt["epoch"] + 1, ckpt["best_f1"]
        print(f"Resumed from epoch {start_epoch}")

    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    freeze_epochs = cfg.get("freeze_epochs", 0)
    for epoch in range(start_epoch, cfg["epochs"]):
        if cfg["model"] != "scratch_cnn":
            # Stage 1: train only the new head. Stage 2: fine-tune everything.
            set_backbone_trainable(model, epoch >= freeze_epochs)
        with Timer() as t:
            tr = train_one_epoch(model, train_loader, criterion, optimizer, scheduler,
                                 device, args.max_batches)
            va = evaluate(model, val_loader, device, args.max_batches, cfg["label_smoothing"])
        row = {
            "epoch": epoch + 1,
            "train_loss": tr["loss"], "train_acc": tr["acc"],
            "val_loss": va["loss"], "val_acc": va["acc"], "val_macro_f1": va["macro_f1"],
            "lr": optimizer.param_groups[-1]["lr"],
            "seconds": t.seconds,
        }
        history.append(row)
        improved = va["macro_f1"] > best_f1
        if improved:
            best_f1 = va["macro_f1"]
            torch.save({"model": model.state_dict(), "config": cfg, "classes": classes,
                        "epoch": epoch + 1}, run_dir / "best.pt")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(), "history": history,
                    "epoch": epoch, "best_f1": best_f1}, run_dir / "last.pt")
        save_json({"model": cfg["model"], "parameters": n_params, "device": str(device),
                   "history": history}, run_dir / "history.json")
        print(f"Epoch {epoch + 1:3d}/{cfg['epochs']}  "
              f"train loss {tr['loss']:.3f} acc {tr['acc']:.3f} | "
              f"val loss {va['loss']:.3f} acc {va['acc']:.3f} F1 {va['macro_f1']:.3f} | "
              f"{t.seconds:.0f}s{'  *best*' if improved else ''}")

    print(f"Finished. Best val macro-F1 {best_f1:.4f}. Outputs in {run_dir}")


if __name__ == "__main__":
    main()
