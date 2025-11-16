import argparse
import json
import os
import random
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn

from data import get_mnist_loaders
from model import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SimpleNet on MNIST."
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=5,
        help="Number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for training.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Learning rate.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Directory where MNIST will be downloaded.",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory for saving trained models.",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        default="assets",
        help="Directory for saving training history and plots.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help='Device to use: "auto", "cpu", or "cuda".',
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def train(
    epochs: int,
    batch_size: int,
    lr: float,
    data_root: str,
    models_dir: str,
    assets_dir: str,
    device: torch.device,
) -> None:
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(assets_dir, exist_ok=True)

    print(f"Using device: {device}")

    train_loader, _ = get_mnist_loaders(batch_size=batch_size, root=data_root)

    model = create_model(device=device.type)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    history: List[Dict] = []

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * inputs.size(0)

            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        avg_loss = running_loss / len(train_loader.dataset)
        accuracy = correct / total if total > 0 else 0.0

        history.append(
            {
                "epoch": epoch,
                "loss": avg_loss,
                "accuracy": accuracy,
            }
        )

        print(
            f"Epoch {epoch}/{epochs}  "
            f"Loss: {avg_loss:.4f}  "
            f"Accuracy: {accuracy * 100:.2f}%"
        )

    # Save model
    model_path = os.path.join(models_dir, "simple_net_model.pth")
    torch.save(model.state_dict(), model_path)
    print(f"Saved model to {model_path}")

    # Save training history
    history_path = os.path.join(assets_dir, "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(f"Saved training history to {history_path}")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = get_device(args.device)

    train(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        data_root=args.data_root,
        models_dir=args.models_dir,
        assets_dir=args.assets_dir,
        device=device,
    )


if __name__ == "__main__":
    main()
