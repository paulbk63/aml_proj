import torch
from torchvision import datasets, transforms

def load_cifar10(batch_size=1):
    transform = transforms.Compose([
        transforms.Resize((64, 64)),
        transforms.ToTensor()
    ])

    train_set = datasets.CIFAR10(
        root="./data/raw",
        train=True,
        download=True,
        transform=transform
    )

    test_set = datasets.CIFAR10(
        root="./data/raw",
        train=False,
        download=True,
        transform=transform
    )

    return train_set, test_set
