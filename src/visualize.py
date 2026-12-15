"""Learning curves and example predictions, saved as PNG files."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image


def plot_learning_curves(history, name, output_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    plt.figure(figsize=(10, 4))

    for position, (key, title) in enumerate(
        [("loss", "Loss"), ("acc", "Accuracy")], start=1
    ):
        plt.subplot(1, 2, position)
        plt.plot(epochs, history[f"train_{key}"], marker=".", label="train")
        plt.plot(epochs, history[f"val_{key}"], marker=".", label="val")
        plt.xlabel("Epoch")
        plt.ylabel(title)
        plt.title(f"{name}: {title}")
        plt.legend()

    plt.tight_layout()
    plt.savefig(Path(output_dir) / "learning_curves.png", dpi=200)
    plt.close()


def plot_predictions(indices, image_paths, labels, predictions,
                     confidences, classes, data_root, heading, path):
    """Show up to three test images with predicted and true classes."""
    plt.figure(figsize=(10, 3.6))

    for position, i in enumerate(indices[:3], start=1):
        plt.subplot(1, 3, position)
        plt.imshow(Image.open(Path(data_root) / image_paths[i]))
        plt.axis("off")
        plt.title(
            f"pred: {classes[predictions[i]]} ({confidences[i]:.2f})\n"
            f"true: {classes[labels[i]]}",
            fontsize=10
        )

    plt.suptitle(heading)
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close()


def plot_errors(top_confusions, image_paths, labels, predictions,
                confidences, classes, data_root, output_dir):
    """For the three most common confusions, show the surest mistakes."""
    for number, pair in enumerate(top_confusions[:3], start=1):
        true_id = classes.index(pair["true"])
        predicted_id = classes.index(pair["predicted"])
        mistakes = [
            i for i in range(len(labels))
            if labels[i] == true_id and predictions[i] == predicted_id
        ]
        mistakes.sort(key=lambda i: confidences[i], reverse=True)

        plot_predictions(
            mistakes, image_paths, labels, predictions, confidences,
            classes, data_root,
            f"{pair['true']} predicted as {pair['predicted']} "
            f"({pair['count']} images)",
            Path(output_dir) / f"errors_{number}.png"
        )
