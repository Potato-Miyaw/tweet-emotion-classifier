"""The training loop shared by the TF-IDF network, the LSTM and the transformers."""

import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .data import LABELS, SEED
from .metrics import score


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU


def make_optimizer(classifier, total_steps):
    """Adam for the small networks; AdamW with warm-up and linear decay for transformers."""
    s = classifier.settings
    parameters = list(classifier.network.parameters())
    if classifier.kind != "transformer":
        optimizer = torch.optim.Adam(
            parameters, lr=s["learning_rate"], weight_decay=s["weight_decay"])
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)

    # "fused" is the same AdamW, done in one GPU step without extra temporary memory.
    # Weight decay is normally not applied to biases and normalisation layers (1-D tensors).
    optimizer = torch.optim.AdamW([
        {"params": [p for p in parameters if p.ndim > 1], "weight_decay": s["weight_decay"]},
        {"params": [p for p in parameters if p.ndim <= 1], "weight_decay": 0.0},
    ], lr=s["learning_rate"], fused=classifier.device.type == "cuda")
    warmup = min(s["warmup_steps"], total_steps // 10)

    def learning_rate_factor(step):
        if step < warmup:
            return step / warmup
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, learning_rate_factor)


def train_one_epoch(classifier, examples, targets, optimizer, scheduler, scaler, epoch):
    """Go through the training data once, in a new order, and return the mean loss."""
    s = classifier.settings
    order = torch.randperm(len(examples), generator=torch.Generator().manual_seed(SEED + epoch))
    loss_function = nn.CrossEntropyLoss()
    classifier.network.train()
    total_loss, steps = 0.0, 0

    for start in range(0, len(order), s["batch_size"]):
        chosen = order[start:start + s["batch_size"]].tolist()
        if len(chosen) < 2:
            continue  # batch normalisation can't train on a single example
        optimizer.zero_grad()
        # A large model may not fit a whole batch in GPU memory. It then goes through in
        # smaller parts whose gradients add up to those of the full batch.
        part_size = s.get("part_size", s["batch_size"])
        for part_start in range(0, len(chosen), part_size):
            part = chosen[part_start:part_start + part_size]
            batch = classifier.collate([examples[i] for i in part])
            with torch.autocast(classifier.device.type, dtype=torch.float16,
                                enabled=classifier.use_mixed_precision):
                loss = loss_function(classifier.logits(batch),
                                     targets[part].to(classifier.device))
            loss = loss * len(part) / len(chosen)
            scaler.scale(loss).backward()
            total_loss += loss.item()
        if "clip_norm" in s:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(classifier.network.parameters(), s["clip_norm"])
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        steps += 1
    return total_loss / steps


def train_network(classifier, train_rows, dev_rows, folder):
    """Train with early stopping and leave the best epoch saved in `folder`.

    "Best" means the highest macro F1 on the development rows. The test set is never
    passed to this function. Progress is saved after each epoch, so running the same
    command again continues an interrupted run.
    """
    s = classifier.settings
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint_path = folder / "checkpoint.pt"

    train_texts, train_labels = zip(*train_rows)
    dev_texts, dev_labels = zip(*dev_rows)
    set_seed()
    classifier.fit_preprocessing(train_texts)
    examples = classifier.encode(train_texts)
    targets = torch.tensor([LABELS.index(label) for label in train_labels])

    steps_per_epoch = -(-len(examples) // s["batch_size"])
    optimizer, scheduler = make_optimizer(classifier, steps_per_epoch * s["epochs"])
    scaler = torch.amp.GradScaler(classifier.device.type, enabled=classifier.use_mixed_precision)

    history = []
    if checkpoint_path.exists():
        saved = torch.load(checkpoint_path, map_location=classifier.device, weights_only=True)
        # part_size only changes memory use, so a run may continue with a smaller one.
        if {**saved["settings"], "part_size": 0} != {**s, "part_size": 0}:
            raise SystemExit(f"{checkpoint_path} has other settings. Delete it to start again.")
        classifier.network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        scaler.load_state_dict(saved["scaler"])
        history = saved["history"]
        print(f"Continuing after epoch {len(history)}")

    while len(history) < s["epochs"]:
        best = max(range(len(history)), key=lambda i: history[i]["dev_macro_f1"], default=0)
        if len(history) - 1 - best >= s["patience"]:
            print(f"No improvement for {s['patience']} epochs, stopping")
            break

        epoch = len(history) + 1
        set_seed(SEED + epoch)
        started = time.time()
        loss = train_one_epoch(
            classifier, examples, targets, optimizer, scheduler, scaler, epoch)
        dev = score(dev_labels, classifier.predict(dev_texts))
        previous_best = max((h["dev_macro_f1"] for h in history), default=-1)
        history.append({
            "epoch": epoch,
            "train_loss": round(loss, 4),
            "dev_accuracy": dev["accuracy"],
            "dev_macro_f1": dev["macro_f1"],
            "seconds": round(time.time() - started, 1),
        })
        print(history[-1], flush=True)

        if dev["macro_f1"] > previous_best:
            classifier.save(folder)
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save({
            "settings": s, "network": classifier.network.state_dict(),
            "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(), "history": history,
        }, temporary)
        os.replace(temporary, checkpoint_path)  # never leaves a half-written checkpoint

    checkpoint_path.unlink(missing_ok=True)
    return history
