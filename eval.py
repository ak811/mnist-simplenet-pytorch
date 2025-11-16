import argparse
import json
import os
from typing import List

import matplotlib.pyplot as plt
import torch

from data import get_mnist_loaders
from model import create_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate SimpleNet on MNIST and generate plots."
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Batch size for evaluation.",
    )
    parser.add_argument(
        "--data-root",
        type=str,
        default="data",
        help="Directory where MNIST is stored.",
    )
    parser.add_argument(
        "--models-dir",
        type=str,
        default="models",
        help="Directory where trained models are stored.",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        default="assets",
        help="Directory where plots and history are stored.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help='Device to use: "auto", "cpu", or "cuda".',
    )
    return parser.parse_args()


def get_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def load_history(history_path: str) -> List[dict]:
    if not os.path.exists(history_path):
        raise FileNotFoundError(
            f"Training history not found at {history_path}. "
            f"Run train.py first."
        )
    with open(history_path, "r", encoding="utf-8") as f:
        history: List[dict] = json.load(f)
    return history


def plot_training_loss(
    history: List[dict],
    output_path: str,
) -> None:
    losses = [entry["loss"] for entry in history]
    epochs = list(range(1, len(losses) + 1))

    plt.figure()
    plt.plot(epochs, losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training loss on MNIST")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved training loss plot to {output_path}")


def plot_sample_predictions(
    model: torch.nn.Module,
    test_loader,
    device: torch.device,
    output_path: str,
    num_images: int = 9,
) -> None:
    model.eval()
    images, labels = next(iter(test_loader))
    images = images.to(device)
    labels = labels.to(device)

    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(dim=1)

    num_images = min(num_images, images.size(0))

    plt.figure(figsize=(6, 6))
    grid_size = int(num_images**0.5)
    if grid_size * grid_size < num_images:
        grid_size += 1

    for i in range(num_images):
        plt.subplot(grid_size, grid_size, i + 1)
        plt.imshow(images[i].cpu().squeeze(), cmap="gray")
        plt.title(f"Pred: {preds[i].item()}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    print(f"Saved prediction samples plot to {output_path}")


def evaluate(
    batch_size: int,
    data_root: str,
    models_dir: str,
    assets_dir: str,
    device: torch.device,
) -> None:
    os.makedirs(assets_dir, exist_ok=True)

    model_path = os.path.join(models_dir, "simple_net_model.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model checkpoint not found at {model_path}. "
            f"Run train.py first."
        )

    print(f"Using device: {device}")

    _, test_loader = get_mnist_loaders(batch_size=batch_size, root=data_root)

    model = create_model(device=device.type)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            preds = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (preds == labels).sum().item()

    accuracy = correct / total if total > 0 else 0.0
    print(f"Test accuracy: {accuracy * 100:.2f}%")

    # Load history and create training loss plot
    history_path = os.path.join(assets_dir, "training_history.json")
    history = load_history(history_path)
    training_loss_path = os.path.join(assets_dir, "training_loss.png")
    plot_training_loss(history, training_loss_path)

    # Create prediction samples plot
    predictions_path = os.path.join(assets_dir, "mnist_predictions.png")
    plot_sample_predictions(model, test_loader, device, predictions_path)


def main() -> None:
    args = parse_args()
    device = get_device(args.device)
    evaluate(
        batch_size=args.batch_size,
        data_root=args.data_root,
        models_dir=args.models_dir,
        assets_dir=args.assets_dir,
        device=device,
    )


if __name__ == "__main__":
    main()
