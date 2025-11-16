from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class SimpleNet(nn.Module):
    """
    Simple fully connected network for MNIST (28x28 grayscale digits).

    Architecture
    -----------
    - Flatten 28x28 to 784
    - Linear(784, 128) + ReLU
    - Linear(128, 10)
    """

    def __init__(self) -> None:
        super().__init__()
        self.fc1 = nn.Linear(784, 128)
        self.fc2 = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x is expected to be [batch_size, 1, 28, 28]
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x


def create_model(device: str = "cpu") -> nn.Module:
    """
    Convenience helper to create and move the model to a device.
    """
    model = SimpleNet()
    return model.to(device)
