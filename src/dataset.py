from torchvision.datasets import Food101
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from torchvision import transforms
from collections import Counter
import csv
from pathlib import Path

class FoodSubset(Dataset):
    def __init__(self, dataset, indices, label_mapping, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.label_mapping = label_mapping
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = self.indices[index]

        image, label = self.dataset[original_index]

        label = self.label_mapping[label]

        if self.transform is not None:
            image = self.transform(image)

        return image, label
    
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

def create_label_mapping(dataset, selected_classes):
    label_mapping = {}

    for new_label, class_name in enumerate(selected_classes):
        original_label = dataset.class_to_idx[class_name]
        label_mapping[original_label] = new_label

    return label_mapping

def filter_indices(dataset, label_mapping):
    indices = []

    for index, label in enumerate(dataset._labels):
        if label in label_mapping:
            indices.append(index)

    return indices

def split_train_validation(dataset, indices, config):
    labels = [dataset._labels[i] for i in indices]

    train_indices, val_indices = train_test_split(
        indices,
        test_size=config["validation_fraction"],
        random_state=config["seed"],
        stratify=labels
    )

    return train_indices, val_indices

def get_transforms(config):
    image_size = config["image_size"]

    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(
            image_size, scale=(0.8, 1.0)
        ),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    eval_transform = transforms.Compose([
        transforms.Resize(int(image_size * 256 / 224)),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std)
    ])

    return train_transform, eval_transform

def get_dataloaders(config):
    train_dataset, test_dataset = download_dataset()

    label_mapping = create_label_mapping(
        train_dataset,
        config["classes"]
    )

    train_indices = filter_indices(
        train_dataset, label_mapping
    )

    test_indices = filter_indices(
        test_dataset, label_mapping
    )

    train_indices, val_indices = split_train_validation(
        train_dataset,
        train_indices,
        config
    )

    train_transform, eval_transform = get_transforms(config)

    train_subset = FoodSubset(
        train_dataset,
        train_indices,
        label_mapping,
        train_transform
    )

    val_subset = FoodSubset(
        train_dataset,
        val_indices,
        label_mapping,
        eval_transform
    )

    test_subset = FoodSubset(
        test_dataset,
        test_indices,
        label_mapping,
        eval_transform
    )

    train_loader = DataLoader(
        train_subset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=config["num_workers"]
    )

    val_loader = DataLoader(
        val_subset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"]
    )

    test_loader = DataLoader(
        test_subset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=config["num_workers"]
    )


    return train_loader, val_loader, test_loader

def verify_distribution(subset, classes):
    labels = [
        subset.label_mapping[subset.dataset._labels[i]]
        for i in subset.indices
    ]

    counts = Counter(labels)

    for label, class_name in enumerate(classes):
        print(f"{class_name:25s}: {counts[label]}")
        
def export_split_manifest(
    train_loader,
    val_loader,
    test_loader,
    classes,
    path="splits.csv"
):
    splits = {
        "train": train_loader.dataset,
        "validation": val_loader.dataset,
        "test": test_loader.dataset
    }

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)

        writer.writerow([
            "image_path",
            "label",
            "class_name",
            "split"
        ])

        for split_name, subset in splits.items():
            for index in subset.indices:
                dataset = subset.dataset

                label = subset.label_mapping[
                    dataset._labels[index]
                ]

                image_path = Path(dataset._image_files[index])

                relative_path = (
                    Path("images")
                    / image_path.parent.name
                    / image_path.name
                )

                writer.writerow([
                    relative_path.as_posix(),
                    label,
                    classes[label],
                    split_name
                ])

    print("Split manifest saved to:", path)