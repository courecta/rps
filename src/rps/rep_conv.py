import torch
import torch.nn as nn
from kan import KAN
import numpy as np
from scipy.stats import wasserstein_distance
from sklearn.neighbors import NearestNeighbors
import pandas as pd
import tqdm
from rps.training import Trainer
import matplotlib.pyplot as plt

class MLPModel(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=2):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, output_dim)
        self.relu = nn.ReLU()
        self.penultimate = None

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        self.penultimate = x.detach()
        return self.fc3(x)

def mutual_knn_alignment(z1, z2, k=10):
    nbrs1 = NearestNeighbors(n_neighbors=k+1).fit(z1)
    nbrs2 = NearestNeighbors(n_neighbors=k+1).fit(z2)
    
    indices1 = nbrs1.kneighbors(z1, return_distance=False)[:, 1:]
    indices2 = nbrs2.kneighbors(z2, return_distance=False)[:, 1:]
    
    alignment = 0
    for i in range(len(z1)):
        set1 = set(indices1[i])
        set2 = set(indices2[i])
        intersection = len(set1.intersection(set2))
        alignment += intersection / k
        
    return alignment / len(z1)

def error_emd(e1, e2):
    dist = 0
    for d in range(e1.shape[1]):
        dist += wasserstein_distance(e1[:, d], e2[:, d])
    return dist / e1.shape[1]

def run_rep_conv(steps=2000, log_every=50):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    trainer = Trainer(mode="control")
    n_probes = 200
    probe_x, probe_target = trainer.generate_data(n=n_probes)
    probe_x = probe_x.to(device)
    probe_target = probe_target.to(device)

    mlp = MLPModel(2, 64, 2).to(device)
    kan_model = KAN(width=[2, 5, 2], grid=5, k=3, device=device)
    
    opt_mlp = torch.optim.Adam(mlp.parameters(), lr=1e-3)
    opt_kan = torch.optim.Adam(kan_model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()

    trajectory = []
    pbar = tqdm.tqdm(total=steps)

    for step in range(steps):
        x_batch, target_batch = trainer.generate_data(n=32)
        x_batch = x_batch.to(device)
        target_batch = target_batch.to(device)

        mlp.train()
        out_mlp = mlp(x_batch)
        loss_mlp = criterion(out_mlp, target_batch)
        opt_mlp.zero_grad()
        loss_mlp.backward()
        opt_mlp.step()

        kan_model.train()
        out_kan = kan_model(x_batch)
        loss_kan = criterion(out_kan, target_batch)
        opt_kan.zero_grad()
        loss_kan.backward()
        opt_kan.step()

        if step % log_every == 0:
            mlp.eval()
            kan_model.eval()
            with torch.no_grad():
                # Forward pass to populate acts
                _ = mlp(probe_x)
                _ = kan_model(probe_x)
                
                err_mlp = (mlp(probe_x) - probe_target).cpu().numpy()
                err_kan = (kan_model(probe_x) - probe_target).cpu().numpy()
                
                z_mlp = mlp.penultimate.cpu().numpy()
                z_kan = kan_model.acts[1].cpu().numpy()
                
                rep_alignment = mutual_knn_alignment(z_mlp, z_kan)
                err_sim = 1.0 / (1.0 + error_emd(err_mlp, err_kan))
                
                trajectory.append({
                    "step": step,
                    "rep_alignment": rep_alignment,
                    "error_similarity": err_sim
                })

        pbar.update(1)
    pbar.close()

    df = pd.DataFrame(trajectory)
    df.to_csv("rep_conv_metrics.csv", index=False)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(df['rep_alignment'], df['error_similarity'], c=df['step'], cmap='viridis')
    plt.colorbar(label='Step')
    plt.xlabel('Internal Rep Alignment (MKNN)')
    plt.ylabel('Output Error Similarity (EMD-based)')
    plt.title('Representational Convergence: Internal vs Output')
    plt.savefig('rep_conv_analysis.png')
    print("Convergence analysis saved to rep_conv_analysis.png")

if __name__ == "__main__":
    run_rep_conv()
