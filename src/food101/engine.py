"""Training and evaluation loops."""

import math
import time

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn


def cosine_with_warmup(optimizer, warmup_steps: int, total_steps: int):
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, loader, criterion, optimizer, scheduler, device,
                    max_batches: int | None = None):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        seen += y.size(0)
    return {"loss": total_loss / seen, "acc": correct / seen}


@torch.no_grad()
def predict(model, loader, device, max_batches: int | None = None,
            label_smoothing: float = 0.0):
    """Return (labels, predicted labels, softmax probabilities, mean loss).

    Pass the training label_smoothing so validation loss is on the same scale
    as training loss in the learning curves.
    """
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum", label_smoothing=label_smoothing)
    labels, probs = [], []
    total_loss, seen = 0.0, 0
    for i, (x, y) in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item()
        seen += y.size(0)
        probs.append(torch.softmax(logits, 1).cpu().numpy())
        labels.append(y.cpu().numpy())
    labels = np.concatenate(labels)
    probs = np.concatenate(probs)
    return labels, probs.argmax(1), probs, total_loss / seen


def evaluate(model, loader, device, max_batches: int | None = None,
             label_smoothing: float = 0.0):
    y, y_pred, _, loss = predict(model, loader, device, max_batches, label_smoothing)
    return {
        "loss": loss,
        "acc": float((y == y_pred).mean()),
        "macro_f1": float(f1_score(y, y_pred, average="macro")),
    }


class Timer:
    def __enter__(self):
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self.start
