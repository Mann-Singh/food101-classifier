import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torchvision import models

from src.train import run_epoch

ARCHS = {
    "resnet18": (models.resnet18, models.ResNet18_Weights.IMAGENET1K_V1),
    "resnet50": (models.resnet50, models.ResNet50_Weights.IMAGENET1K_V2),
}

def build_resnet(num_classes = 20, arch = "resnet50", dropout = 0.3):
    fn, weights = ARCHS[arch]
    model = fn(weights = weights)
    model.fc = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(model.fc.in_features, num_classes),
    )
    return model

def set_backbone_trainable(model, trainable):
    for name, p in model.named_parameters():
        if not name.startswith("fc."):
            p.requires_grad = trainable

def fit_resnet(model, train_loader, val_loader, config, device):
    model_name = config["model_name"]
    cfg = config[model_name]

    criterion = nn.CrossEntropyLoss(label_smoothing = cfg["label_smoothing"])

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time": [],
    }

    checkpoint_dir = Path(config["checkpoint_dir"])
    results_dir = Path(config["results_dir"]) / model_name
    checkpoint_dir.mkdir(parents = True, exist_ok = True)
    results_dir.mkdir(parents = True, exist_ok = True)

    stages = [
        ("head", cfg["head_epochs"], False),
        ("finetune", cfg["finetune_epochs"], True),
    ]
    total_epochs = cfg["head_epochs"] + cfg["finetune_epochs"]
    best_acc = -1.0
    epoch = 0

    for stage, n_epochs, unfreeze in stages:
        if n_epochs == 0:
            continue

        set_backbone_trainable(model, unfreeze)

        head = [p for n, p in model.named_parameters() if n.startswith("fc.")]
        groups = [{"params": head, "lr": cfg["head_lr"]}]
        if unfreeze:
            backbone = [p for n, p in model.named_parameters()
                        if not n.startswith("fc.")]
            groups.append({"params": backbone, "lr": cfg["backbone_lr"]})

        optimizer = torch.optim.AdamW(groups, weight_decay = cfg["weight_decay"])
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = n_epochs)

        for _ in range(n_epochs):
            epoch += 1
            start = time.perf_counter()

            train_loss, train_acc = run_epoch(
                model, train_loader, criterion, device, optimizer
            )
            val_loss, val_acc = run_epoch(
                model, val_loader, criterion, device
            )
            scheduler.step()

            elapsed = time.perf_counter() - start

            history["train_loss"].append(train_loss)
            history["train_acc"].append(train_acc)
            history["val_loss"].append(val_loss)
            history["val_acc"].append(val_acc)
            history["epoch_time"].append(elapsed)

            print(
                f"[{stage}] Epoch {epoch}/{total_epochs} "
                f"train loss {train_loss:.4f} "
                f"acc {train_acc:.4f} "
                f"val loss {val_loss:.4f} "
                f"acc {val_acc:.4f}"
            )
            print(f"Epoch time: {elapsed:.2f}s")

            if val_acc > best_acc:
                best_acc = val_acc
                torch.save(
                    model.state_dict(),
                    checkpoint_dir / f"{model_name}_best.pth"
                )
                print("Best model saved")

            with open(results_dir / "history.json", "w") as f:
                json.dump(history, f, indent = 4)

    return history