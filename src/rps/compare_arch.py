import torch
import torch.nn as nn
from kan import KAN
import numpy as np
from sklearn.metrics import silhouette_score
import pandas as pd
import tqdm
from rps.training import Trainer
import os
import matplotlib.pyplot as plt

class MLPModel(nn.Module):
    def __init__(self, input_dim=2, hidden_dim=64, output_dim=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
    def forward(self, x):
        return self.net(x)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def run_rigorous_comparison(steps=2000, log_every=10, n_seeds=3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    trainer = Trainer(mode="control")
    n_probes = 500
    probe_x, probe_target = trainer.generate_data(n=n_probes)
    probe_x = probe_x.to(device)
    probe_target = probe_target.to(device)
    
    x_np = probe_x.cpu().numpy()
    labels = (x_np[:, 0] > 0).astype(int) + (x_np[:, 1] > 0).astype(int) * 2

    # Architectures to test
    def get_models():
        mlp = MLPModel(2, 64, 2).to(device)
        # MultKAN with mult_arity=2 to allow explicit multiplication
        kan_model = KAN(width=[2, 5, 2], grid=5, k=3, mult_arity=2, device=device)
        return {"MLP": mlp, "MultKAN": kan_model}

    all_results = []

    for seed in range(n_seeds):
        torch.manual_seed(seed)
        np.random.seed(seed)
        print(f"\n--- Running Seed {seed} ---")
        
        models = get_models()
        if seed == 0:
            for name, model in models.items():
                print(f"{name} Parameter Count: {count_parameters(model)}")

        for name, model in models.items():
            print(f"Training {name} (Seed {seed})...")
            optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
            criterion = nn.MSELoss()
            
            pbar = tqdm.tqdm(total=steps)
            for step in range(steps):
                if step % log_every == 0:
                    model.eval()
                    with torch.no_grad():
                        output = model(probe_x)
                        error = (output - probe_target).cpu().numpy()
                        error_mag = np.linalg.norm(error, axis=1).mean()
                        try:
                            sil = silhouette_score(error, labels)
                        except:
                            sil = 0.0
                        all_results.append({
                            "seed": seed,
                            "arch": name,
                            "step": step,
                            "error_mag": error_mag,
                            "silhouette": sil
                        })
                    model.train()

                x_batch, target_batch = trainer.generate_data(n=32)
                x_batch = x_batch.to(device)
                target_batch = target_batch.to(device)
                
                output = model(x_batch)
                loss = criterion(output, target_batch)
                
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                pbar.update(1)
            pbar.close()

    # Process and Plot
    df = pd.DataFrame(all_results)
    df.to_csv("rigorous_comparison_results.csv", index=False)
    
    summary = df.groupby(['arch', 'step']).agg({
        'silhouette': ['mean', 'std'],
        'error_mag': ['mean', 'std']
    }).reset_index()
    summary.columns = ['arch', 'step', 'sil_mean', 'sil_std', 'mag_mean', 'mag_std']

    plt.figure(figsize=(12, 8))
    for name in ["MLP", "MultKAN"]:
        arch_data = summary[summary['arch'] == name]
        plt.plot(arch_data['step'], arch_data['sil_mean'], label=f'{name} (Mean)')
        plt.fill_between(arch_data['step'], 
                         arch_data['sil_mean'] - arch_data['sil_std'],
                         arch_data['sil_mean'] + arch_data['sil_std'], 
                         alpha=0.2)
    
    plt.title('Rigorous Error Morphology: MLP vs MultKAN (3 Seeds)')
    plt.xlabel('Step')
    plt.ylabel('Silhouette Score (Mean +/- Std)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig('arch_comparison_rigorous.png')
    
    print("\nRigorous comparison complete. Plot saved to arch_comparison_rigorous.png")
    
    # Final stats report
    for name in ["MLP", "MultKAN"]:
        arch_data = summary[summary['arch'] == name]
        peak = arch_data.loc[arch_data['sil_mean'].idxmax()]
        print(f"\n{name} Peak Stats:")
        print(f"  Step: {peak['step']}")
        print(f"  Max Silhouette: {peak['sil_mean']:.4f} (+/- {peak['sil_std']:.4f})")
        print(f"  Final Error: {arch_data.iloc[-1]['mag_mean']:.4f}")

if __name__ == "__main__":
    run_rigorous_comparison()
