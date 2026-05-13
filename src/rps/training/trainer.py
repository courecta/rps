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
        mode: str = "inverted",
        error_reg_weight: float = 0.1,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.mode = mode
        self.main_net = MainNet(input_dim, hidden_dim, output_dim).to(self.device)
        self.error_memory = ErrorMemory(input_dim, output_dim, bottleneck_dim).to(self.device)

        self.opt_main = torch.optim.Adam(self.main_net.parameters(), lr=lr)
        self.opt_memory = torch.optim.Adam(self.error_memory.parameters(), lr=lr)

        self.mse = nn.MSELoss(reduction="mean")
        self.max_grad_norm = 0.5
        self.error_reg_weight = error_reg_weight
        
        # Cache for random grid
        self.grid_table = None

    def step(self, x: torch.Tensor, target: torch.Tensor):
        x = x.to(self.device)
        target = target.to(self.device)

        error = self.main_net.get_error(x, target)
        error_detached = error.detach()
        predicted_error = self.error_memory.predict_error(x)

        memory_loss = self.mse(predicted_error, error_detached)

        self.opt_memory.zero_grad()
        memory_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.error_memory.parameters(), self.max_grad_norm)
        self.opt_memory.step()

        output = self.main_net(x)
        error_for_main = output - target

        if self.mode == "control" or self.mode == "passive":
            main_loss = self.mse(output, target)
        else:
            predicted_error_for_main = self.error_memory.predict_error(x)
            main_loss = self.mse(predicted_error_for_main, error_for_main)
            main_loss = main_loss + self.error_reg_weight * self.mse(error_for_main, torch.zeros_like(error_for_main))

        self.opt_main.zero_grad()
        main_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.main_net.parameters(), self.max_grad_norm)
        self.opt_main.step()

        return {
            "memory_loss": memory_loss.item(),
            "main_loss": main_loss.item(),
            "error_mean": error.abs().mean().item(),
        }

    def generate_data(self, n: int = 1000, scale: float = 1.0, offset: float = 0.0):
        x = (torch.rand(n, 2) * 2 - 1) * scale + offset
        t1 = torch.sin(4 * x[:, 0]) * torch.cos(4 * x[:, 1])
        t2 = torch.cos(4 * x[:, 0]) * torch.sin(4 * x[:, 1])
        target = torch.stack([t1, t2], dim=1)
        return x, target

    def generate_random_grid_data(self, n: int = 1000, grid_size: int = 10):
        if self.grid_table is None:
            # Fixed random table for this trainer instance
            self.grid_table = torch.randn(grid_size, grid_size, 2)
        
        x = torch.rand(n, 2) * 2 - 1  # [-1, 1]
        
        # Map x to grid indices [0, grid_size-1]
        ix = ((x[:, 0] + 1) / 2 * grid_size).long().clamp(0, grid_size - 1)
        iy = ((x[:, 1] + 1) / 2 * grid_size).long().clamp(0, grid_size - 1)
        
        target = self.grid_table[ix, iy]
        
        # Label is the flattened index
        labels = ix * grid_size + iy
        
        return x, target, labels

    def generate_ood_data(self, n: int = 1000, dist_scale: float = 3.0):
        return self.generate_data(n=n, scale=1.0, offset=dist_scale)

    def train(self, steps: int = 1000, batch_size: int = 32):
        x, target = self.generate_data(n=10000)
        dataset = TensorDataset(x, target)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

        history = []
        for step, (x_batch, target_batch) in enumerate(loader):
            if step >= steps:
                break
            metrics = self.step(x_batch, target_batch)
            if step % 100 == 0:
                print(f"Step {step}: memory_loss={metrics['memory_loss']:.4f}, "
                      f"main_loss={metrics['main_loss']:.4f}, "
                      f"error_mean={metrics['error_mean']:.4f}")
                history.append({"step": step, **metrics})

        return history