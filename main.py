from src.dataset import download_dataset

def main():
    train_dataset, test_dataset = download_dataset()

    print("Training images:", len(train_dataset))
    print("Testing images:", len(test_dataset))
    print("Number of classes:", len(train_dataset.classes))
    print("Classes:", train_dataset.classes)

if __name__ == "__main__":
    main()