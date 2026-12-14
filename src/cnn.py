import torch
import torch.nn as nn


def CustomCNN(num_classes=20):
    model = nn.Sequential(
        # Input: 3 x 224 x 224

        # Block 1
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.Conv2d(32, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 32 x 112 x 112

        # Block 2
        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),
        nn.Conv2d(64, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(),        
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 64 x 56 x 56

        # Block 3
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),
        nn.Conv2d(128, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(),        
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 128 x 28 x 28

        # Block 4
        nn.Conv2d(128, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),
        nn.Conv2d(256, 256, kernel_size=3, padding=1),
        nn.BatchNorm2d(256),
        nn.ReLU(),        
        nn.MaxPool2d(kernel_size=2, stride=2),
        # 256 x 14 x 14

        # Classifier
        nn.AdaptiveAvgPool2d((2, 2)),
        nn.Flatten(),

        nn.Linear(256 * 2 * 2, 256),
        nn.ReLU(),
        nn.Dropout(0.3),

        nn.Linear(256, num_classes)
    )

    return model


def BaselineCNN(num_classes=20):
    """First CNN: one conv layer per block and a smaller classifier head."""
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
