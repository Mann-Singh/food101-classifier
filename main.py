from src.dataset import get_dataloaders
from src.utils import load_config, get_device, set_seed
from src.dataset import get_dataloaders, verify_distribution, export_split_manifest

def main():
    config = load_config()
    set_seed(config["seed"])
    device = get_device()

    print("Using device:", device)

    train_loader, val_loader, test_loader = get_dataloaders(config)

    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Testing images:", len(test_loader.dataset))

    print("Training batches:", len(train_loader))
    print("Validation batches:", len(val_loader))
    print("Testing batches:", len(test_loader))

    images, labels = next(iter(train_loader))

    print("Image batch shape:", images.shape)
    print("Label batch shape:", labels.shape)
    print("Labels:", labels)
    print("\nTraining distribution:")

    verify_distribution(train_loader.dataset, config["classes"])

    print("\nValidation distribution:")
    verify_distribution(val_loader.dataset, config["classes"])

    print("\nTesting distribution:")
    verify_distribution(test_loader.dataset, config["classes"])
    
    export_split_manifest(
    train_loader,
    val_loader,
    test_loader,
    config["classes"]
)
if __name__ == "__main__":
    main()