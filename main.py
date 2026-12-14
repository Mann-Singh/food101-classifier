import argparse

from src.dataset import get_dataloaders
from src.cnn import CustomCNN, BaselineCNN
from src.train import fit
from src.utils import (
    load_config,
    get_device,
    set_seed,
    count_parameters
)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model",
        choices=["cnn", "cnn_baseline", "resnet"],
        default="cnn"
    )

    parser.add_argument("--epochs", type=int, default=None)

    args = parser.parse_args()

    config = load_config()
    config["model_name"] = args.model

    if args.epochs is not None:
        config[args.model]["epochs"] = args.epochs

    set_seed(config["seed"])
    device = get_device()

    print("Using device:", device)

    train_loader, val_loader, test_loader = get_dataloaders(config)

    if args.model == "cnn":
        model = CustomCNN(config["num_classes"])
    elif args.model == "cnn_baseline":
        model = BaselineCNN(config["num_classes"])
    else:
        from src.resnet import build_resnet
        model = build_resnet(config["num_classes"])

    model = model.to(device)

    print("Model:", args.model)
    print("Trainable parameters:", count_parameters(model))

    history = fit(
        model,
        train_loader,
        val_loader,
        config,
        device
    )

    print("\nTraining complete")
    print(f"Best validation accuracy: {max(history['val_acc']):.2%}")


if __name__ == "__main__":
    main()