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
        if depth > 0:
            self.left = EMLNode(depth - 1, input_dim)
            self.right = EMLNode(depth - 1, input_dim)
        
        # Weights for selection: 0=1, 1=x, 2=eml(left, right)
        self.w = nn.Parameter(torch.randn(3))
        
    def eml_op(self, x, y):
        # eml(x, y) = exp(x) - log|y + eps|
        return torch.exp(x) - torch.log(torch.abs(y) + 1e-6)

    def forward(self, x, temp=1.0):
        # x is (N, 1)
        probs = F.softmax(self.w / temp, dim=0)
        
        val_const = torch.ones_like(x)
        val_input = x
        
        if self.depth > 0:
            val_left = self.left(x, temp)
            val_right = self.right(x, temp)
            val_eml = self.eml_op(val_left, val_right)
        else:
            val_eml = torch.zeros_like(x) # Placeholder for leaf
            
        return probs[0] * val_const + probs[1] * val_input + probs[2] * val_eml

def run_eml_experiment(steps=3000, log_every=20):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Task: y = exp(x) - 1
    # This is exactly eml(x, e^1)
    # Target function
    def target_fn(x):
        return torch.exp(x) - 1.0

    model = EMLNode(depth=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    
    # Probes
    probe_x = torch.linspace(-1, 1, 200).view(-1, 1).to(device)
    probe_y = target_fn(probe_x)
    
    # Quadrant labels for silhouette (just sign of x)
    labels = (probe_x.cpu().numpy() > 0).astype(int).flatten()

    trajectory = []
    
    for step in tqdm.tqdm(range(steps)):
        # Temperature annealing for "snapping"
        # Start soft, go hard
        temp = max(0.01, 1.0 - step / 2000.0)
        
        model.train()
        x_train = (torch.rand(32, 1) * 2 - 1).to(device)
        y_train = target_fn(x_train)
        
        out = model(x_train, temp)
        loss = F.mse_loss(out, y_train)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % log_every == 0:
            model.eval()
            with torch.no_grad():
                pred = model(probe_x, temp)
                error = (pred - probe_y).cpu().numpy()
                error_mag = np.linalg.norm(error) / len(error)
                
                # We need at least 2 dimensions for silhouette or treat as 1D
                # Silhouette works on 1D if we reshape
                try:
                    sil = silhouette_score(error.reshape(-1, 1), labels)
                except:
                    sil = 0.0
                
                # Check "Binarity" - how close weights are to one-hot
                # We'll check the root node
                probs = F.softmax(model.w / temp, dim=0)
                binarity = probs.max().item()
                
                trajectory.append({
                    "step": step,
                    "loss": loss.item(),
                    "error_mag": error_mag,
                    "silhouette": sil,
                    "binarity": binarity,
                    "temp": temp
                })

    df = pd.DataFrame(trajectory)
    df.to_csv("eml_metrics.csv", index=False)
    
    # Plot
    fig, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(df['step'], df['error_mag'], color='red', label='Error Mag')
    ax1.set_yscale('log')
    ax2 = ax1.twinx()
    ax2.plot(df['step'], df['silhouette'], color='blue', label='Silhouette')
    ax2.plot(df['step'], df['binarity'], color='green', linestyle='--', label='Binarity (Snapping)')
    
    plt.title('EML Tree: Formula Snapping and Error Morphology')
    plt.savefig('eml_analysis.png')
    print("EML analysis saved to eml_analysis.png")

if __name__ == "__main__":
    run_eml_experiment()
