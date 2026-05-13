import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
import tqdm
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt

class EMLNode(nn.Module):
    def __init__(self, depth, input_dim=1):
        super().__init__()
        self.depth = depth
        self.input_dim = input_dim
        if depth > 0:
            self.left = EMLNode(depth - 1, input_dim)
            self.right = EMLNode(depth - 1, input_dim)
        
        # Weights for selection: 0=1, 1=x_0, [2=x_1 if input_dim>1], etc.
        # Let's support up to 2 input dimensions
        self.n_choices = 2 + input_dim # 1, x_0, ..., eml
        self.w = nn.Parameter(torch.randn(self.n_choices))
        
    def eml_op(self, x, y):
        return torch.exp(x) - torch.log(torch.abs(y) + 1e-6)

    def forward(self, x, temp=1.0):
        # x is (N, input_dim)
        probs = F.softmax(self.w / temp, dim=0)
        
        val_const = torch.ones(x.shape[0], 1, device=x.device)
        choices = [val_const]
        for i in range(self.input_dim):
            choices.append(x[:, i:i+1])
            
        if self.depth > 0:
            val_left = self.left(x, temp)
            val_right = self.right(x, temp)
            val_eml = self.eml_op(val_left, val_right)
        else:
            val_eml = torch.zeros_like(val_const)
            
        choices.append(val_eml)
        
        out = 0
        for i, val in enumerate(choices):
            out += probs[i] * val
        return out

def run_eml_rigorous(target_name, target_fn, input_dim=1, steps=3000):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EMLNode(depth=2, input_dim=input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    
    # Probes
    if input_dim == 1:
        probe_x = torch.linspace(-1, 1, 200).view(-1, 1).to(device)
        labels = (probe_x.cpu().numpy() > 0).astype(int).flatten()
    else:
        # 2D Grid
        x = np.linspace(-1, 1, 20)
        xx, yy = np.meshgrid(x, x)
        probe_x = torch.tensor(np.stack([xx.flatten(), yy.flatten()], axis=1), dtype=torch.float32).to(device)
        labels = (probe_x.cpu().numpy()[:, 0] > 0).astype(int) # Quadrant label
        
    probe_y = target_fn(probe_x)

    trajectory = []
    
    for step in range(steps):
        temp = max(0.01, 1.0 - step / 2000.0)
        
        model.train()
        if input_dim == 1:
            x_train = (torch.rand(32, 1) * 2 - 1).to(device)
        else:
            x_train = (torch.rand(32, 2) * 2 - 1).to(device)
        y_train = target_fn(x_train)
        
        out = model(x_train, temp)
        loss = F.mse_loss(out, y_train)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % 20 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(probe_x, temp)
                error = (pred - probe_y).cpu().numpy()
                error_mag = np.linalg.norm(error) / len(error)
                try:
                    # Use absolute error for silhouette to see structure in magnitude
                    sil = silhouette_score(np.abs(error).reshape(-1, 1), labels)
                except:
                    sil = 0.0
                
                probs = F.softmax(model.w / temp, dim=0)
                binarity = probs.max().item()
                
                trajectory.append({
                    "step": step,
                    "loss": loss.item(),
                    "silhouette": sil,
                    "binarity": binarity
                })

    df = pd.DataFrame(trajectory)
    return df

def main():
    tasks = {
        "exp(x)-1": (lambda x: torch.exp(x) - 1.0, 1),
        "exp(x)": (lambda x: torch.exp(x), 1),
        "sin(x)": (lambda x: torch.sin(x), 1),
        "x*y": (lambda x: x[:, 0:1] * x[:, 1:2], 2)
    }
    
    all_summaries = []
    
    for name, (fn, dim) in tasks.items():
        print(f"Running Rigorous EML for {name}...")
        df = run_eml_rigorous(name, fn, input_dim=dim)
        
        # Capture Peak
        peak_idx = df['silhouette'].idxmax()
        peak_row = df.iloc[peak_idx]
        final_row = df.iloc[-1]
        
        all_summaries.append({
            "task": name,
            "peak_sil": peak_row['silhouette'],
            "peak_step": peak_row['step'],
            "final_sil": final_row['silhouette'],
            "final_loss": final_row['loss'],
            "snapped": final_row['binarity'] > 0.99
        })
        
        # Plot
        plt.figure()
        plt.plot(df['step'], df['silhouette'], label='Silhouette')
        plt.plot(df['step'], df['binarity'], label='Binarity', linestyle='--')
        plt.title(f"EML Snapping: {name}")
        plt.savefig(f"eml_rigorous_{name}.png")
        plt.close()

    summary_df = pd.DataFrame(all_summaries)
    summary_df.to_csv("eml_rigorous_summary.csv", index=False)
    print("\n--- Rigorous EML Replication Summary ---")
    print(summary_df)

if __name__ == "__main__":
    main()
