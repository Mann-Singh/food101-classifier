import torch
import torch.nn as nn
import json
import time

from pathlib import Path
from tqdm import tqdm

def CustomCNN(num_classes=20):
    model = nn.Sequential(
        # Input: 3 x 224 x 224

        # Block 1
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 32 x 112 x 112

        # Block 2
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 64 x 56 x 56

        # Block 3
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 128 x 28 x 28

        # Block 4
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 256 x 14 x 14

        # Classifier
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),

        nn.Linear(256, 128),
        nn.ReLU(),
        nn.Dropout(0.3),

        nn.Linear(128, num_classes)
    )

    return model
def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None

    model.train() if train else model.eval()

    total_loss = 0.0
    total_correct = 0
    total = 0

    context = torch.enable_grad() if train else torch.no_grad()

    with context:
        for images, labels in tqdm(loader):
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)

            total_correct += (
                logits.argmax(dim=1) == labels
            ).sum().item()

            total += labels.size(0)

    return total_loss / total, total_correct / total

def fit(model, train_loader, val_loader, config, device):

    model_name = config["model_name"]

    EPOCHS = config[model_name]["epochs"]
    learning_rate = config[model_name]["learning_rate"]

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate
    )

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "epoch_time": []
    }

    checkpoint_dir = Path(config["checkpoint_dir"])
    results_dir = Path(config["results_dir"]) / model_name

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Record the settings used for this run, including any --epochs override
    with open(results_dir / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    best_acc = -1.0

    for epoch in range(1, EPOCHS + 1):

        start = time.perf_counter()

        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )

        val_loss, val_acc = run_epoch(
            model, val_loader, criterion, device
        )

        elapsed = time.perf_counter() - start

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["epoch_time"].append(elapsed)

        print(
            f"Epoch {epoch}/{EPOCHS} "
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
            json.dump(history, f, indent=4)

    return history