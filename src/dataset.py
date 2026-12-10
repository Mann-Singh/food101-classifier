from torchvision.datasets import Food101

def download_dataset():
    train_dataset = Food101(
        root="data",
        split="train",
        download=True
    )

    test_dataset = Food101(
        root="data",
        split="test",
        download=True
    )

    return train_dataset, test_dataset