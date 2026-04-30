import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from rps.models import MainNet, ErrorMemory


class Trainer:
    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 32,
        output_dim: int = 2,
        bottleneck_dim: int = 4,
        lr: float = 1e-3,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.main_net = MainNet(input_dim, hidden_dim, output_dim).to(self.device)
        self.error_memory = ErrorMemory(input_dim, output_dim, bottleneck_dim).to(self.device)

        self.opt_main = torch.optim.Adam(self.main_net.parameters(), lr=lr)
        self.opt_memory = torch.optim.Adam(self.error_memory.parameters(), lr=lr)

        self.mse = nn.MSELoss(reduction="mean")

    def step(self, x: torch.Tensor, target: torch.Tensor):
        x = x.to(self.device)
        target = target.to(self.device)

        error = self.main_net.get_error(x, target)
        predicted_error = self.error_memory.predict_error(x)

        memory_loss = self.mse(predicted_error, error.detach())
        main_loss = -self.mse(predicted_error, error)

        self.opt_memory.zero_grad()
        memory_loss.backward()
        self.opt_memory.step()

        self.opt_main.zero_grad()
        main_loss.backward()
        self.opt_main.step()

        return {
            "memory_loss": memory_loss.item(),
            "main_loss": main_loss.item(),
            "error_mean": error.abs().mean().item(),
        }

    def generate_data(self, n: int = 1000):
        x = torch.randn(n, 2)
        target = torch.randn(n, 2)
        return x, target

    def train(self, steps: int = 1000, batch_size: int = 32):
        x, target = self.generate_data(n=10000)
        dataset = TensorDataset(x, target)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        for step, (x_batch, target_batch) in enumerate(loader):
            metrics = self.step(x_batch, target_batch)
            if step % 100 == 0:
                print(f"Step {step}: memory_loss={metrics['memory_loss']:.4f}, "
                      f"main_loss={metrics['main_loss']:.4f}, "
                      f"error_mean={metrics['error_mean']:.4f}")

        return metrics