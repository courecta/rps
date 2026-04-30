import torch
import torch.nn as nn


class ErrorMemory(nn.Module):
    def __init__(self, input_dim: int, error_dim: int, bottleneck_dim: int = 4):
        super().__init__()
        self.bottleneck_dim = bottleneck_dim
        self.memory = nn.Sequential(
            nn.Linear(input_dim, bottleneck_dim),
            nn.Tanh(),
            nn.Linear(bottleneck_dim, error_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.memory(x)

    def predict_error(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward(x)