from typing import Tuple

from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_mnist_loaders(
    batch_size: int = 64,
    root: str = "data",
) -> Tuple[DataLoader, DataLoader]:
    """
    Create training and test DataLoaders for MNIST.

    Parameters
    ----------
    batch_size : int
        Number of samples per batch.
    root : str
        Root directory for the dataset.

    Returns
    -------
    train_loader : DataLoader
    test_loader : DataLoader
    """
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    train_ds = datasets.MNIST(
        root=root,
        train=True,
        download=True,
        transform=transform,
    )
    test_ds = datasets.MNIST(
        root=root,
        train=False,
        download=True,
        transform=transform,
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader
