"""Evaluate a saved best checkpoint on the test set.

Usage (from the repository root):
    python -m src.evaluate --model cnn
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from tqdm import tqdm

from src.cnn import BaselineCNN, CustomCNN
from src.dataset import get_dataloaders
from src.utils import get_device, load_config


def build_model(name, num_classes, config = None):
    if name == "cnn":
        return CustomCNN(num_classes)
    if name == "cnn_baseline":
        return BaselineCNN(num_classes)

    from src.resnet import build_resnet
    arch = config["resnet"]["arch"] if config else "resnet50"
    return build_resnet(num_classes, arch)


def predict(model, loader, device):
    """Return true labels, predicted labels and prediction confidences."""
    model.eval()
    labels, predictions, confidences = [], [], []

    with torch.no_grad():
        for images, targets in tqdm(loader):
            probabilities = model(images.to(device)).softmax(dim=1).cpu()
            confidence, predicted = probabilities.max(dim=1)

            labels.extend(targets.tolist())
            predictions.extend(predicted.tolist())
            confidences.extend(confidence.tolist())

    return labels, predictions, confidences


def save_confusion_matrix(matrix, classes, title, path):
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
    )
    plt.title(title)
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def save_results(labels, predictions, confidences, image_paths,
                 classes, name, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    class_ids = list(range(len(classes)))

    matrix = confusion_matrix(labels, predictions, labels=class_ids)

    # Off-diagonal cells, largest first: the most common confusions
    confused = sorted(
        (
            (int(matrix[i, j]), classes[i], classes[j])
            for i in class_ids
            for j in class_ids
            if i != j and matrix[i, j] > 0
        ),
        reverse=True,
    )[:10]

    metrics = {
        "model": name,
        "test_images": len(labels),
        "accuracy": accuracy_score(labels, predictions),
        "macro_f1": f1_score(
            labels, predictions, labels=class_ids,
            average="macro", zero_division=0
        ),
        "per_class": classification_report(
            labels, predictions, labels=class_ids, target_names=classes,
            output_dict=True, zero_division=0
        ),
        "top_confusions": [
            {"true": true, "predicted": predicted, "count": count}
            for count, true, predicted in confused
        ],
    }

    with open(output_dir / "test_metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    with open(output_dir / "confusion_matrix.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted"] + classes)
        for class_name, row in zip(classes, matrix.tolist()):
            writer.writerow([class_name] + row)

    save_confusion_matrix(
        matrix, classes, f"Test confusion matrix: {name}",
        output_dir / "confusion_matrix.png"
    )

    # One row per test image, used later to pick example errors
    with open(output_dir / "predictions.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_path", "true", "predicted", "confidence"])
        for path, true, predicted, confidence in zip(
            image_paths, labels, predictions, confidences
        ):
            writer.writerow(
                [path, classes[true], classes[predicted], f"{confidence:.4f}"]
            )

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["cnn", "cnn_baseline", "resnet"],
        required=True
    )
    parser.add_argument("--checkpoint", default=None)
    args = parser.parse_args()

    config = load_config()
    checkpoint = Path(
        args.checkpoint
        or Path(config["checkpoint_dir"]) / f"{args.model}_best.pth"
    )
    if not checkpoint.is_file():
        raise SystemExit(
            f"No checkpoint at {checkpoint}. "
            f"Train first: python main.py --model {args.model}"
        )

    device = get_device()
    print("Using device:", device)

    _, _, test_loader = get_dataloaders(config)

    model = build_model(args.model, config["num_classes"], config)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    model = model.to(device)

    labels, predictions, confidences = predict(model, test_loader, device)

    subset = test_loader.dataset
    image_paths = []
    for index in subset.indices:
        path = Path(subset.dataset._image_files[index])
        image_paths.append(f"images/{path.parent.name}/{path.name}")

    output_dir = Path(config["results_dir"]) / args.model
    metrics = save_results(
        labels, predictions, confidences, image_paths,
        config["classes"], args.model, output_dir
    )

    print(f"Test accuracy: {metrics['accuracy']:.2%}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    main()
