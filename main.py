"""Food-101 classification on 20 classes.

    python main.py --model cnn                train, then evaluate
    python main.py --model cnn --eval-only    evaluate the saved checkpoint
"""
import argparse
import json
from pathlib import Path

import torch

from src.dataset import get_dataloaders
from src.evaluate import build_model, predict, save_results
from src.train import fit
from src.utils import (
    load_config,
    get_device,
    set_seed,
    count_parameters
)
from src.visualize import (
    plot_learning_curves,
    plot_predictions,
    plot_errors
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        choices=["cnn", "cnn_baseline", "resnet"],
        default="cnn"
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args()

    # 1. Setup
    config = load_config()
    config["model_name"] = args.model
    if args.epochs is not None:
        config[args.model]["epochs"] = args.epochs

    set_seed(config["seed"])
    device = get_device()
    print("Using device:", device)

    classes = config["classes"]
    results_dir = Path(config["results_dir"]) / args.model
    checkpoint = Path(config["checkpoint_dir"]) / f"{args.model}_best.pth"

    if args.eval_only and not checkpoint.is_file():
        raise SystemExit(
            f"No checkpoint at {checkpoint}. Run without --eval-only first."
        )

    # 2. Load the dataset
    train_loader, val_loader, test_loader = get_dataloaders(config)
    print(
        "train:", len(train_loader.dataset),
        " val:", len(val_loader.dataset),
        " test:", len(test_loader.dataset)
    )

    # 3. Build the model
    model = build_model(args.model, config["num_classes"], config).to(device)
    print("Model:", args.model)
    print(model)
    print("Trainable parameters:", count_parameters(model))

    # 4. Train (loss and optimizer are set up in src/train.py)
    if not args.eval_only:
        if args.model == "resnet":
            from src.resnet import fit_resnet
            fit_resnet(model, train_loader, val_loader, config, device)
        else:
            fit(model, train_loader, val_loader, config, device)

    # 5. Learning curves
    with open(results_dir / "history.json") as f:
        history = json.load(f)
    plot_learning_curves(history, args.model, results_dir)
    print(f"Best validation accuracy: {max(history['val_acc']):.2%}")

    # 6. Evaluate the best checkpoint on the test set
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

    metrics = save_results(
        labels, predictions, confidences, image_paths,
        classes, args.model, results_dir
    )
    print(f"Test accuracy: {metrics['accuracy']:.2%}")
    print(f"Macro-F1: {metrics['macro_f1']:.4f}")

    # 7. Example predictions and errors
    data_root = Path(config["data_dir"]) / "food-101"
    plot_predictions(
        [0, 1, 2], image_paths, labels, predictions, confidences,
        classes, data_root, "First three test images",
        results_dir / "first_predictions.png"
    )
    plot_errors(
        metrics["top_confusions"], image_paths, labels, predictions,
        confidences, classes, data_root, results_dir
    )
    print("Results saved to:", results_dir)


if __name__ == "__main__":
    main()
