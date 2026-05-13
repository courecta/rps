import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import silhouette_score
import pandas as pd
from rps.training import Trainer
import tqdm
import argparse

def run_trajectory_experiment(task_type="checkerboard", steps=2000, log_every=10):
    # Initialize a standard trainer in control mode
    trainer = Trainer(mode="control", hidden_dim=64)
    
    # Generate fixed Probe Set
    n_probes = 1000 # Increased for random grid
    if task_type == "random_grid":
        probe_x, probe_target, labels = trainer.generate_random_grid_data(n=n_probes)
    else:
        probe_x, probe_target = trainer.generate_data(n=n_probes)
        x_np = probe_x.cpu().numpy()
        labels = (x_np[:, 0] > 0).astype(int) + (x_np[:, 1] > 0).astype(int) * 2
    
    probe_x = probe_x.to(trainer.device)
    probe_target = probe_target.to(trainer.device)
    
    # Storage for trajectory
    trajectory = []
    error_snapshots = []
    
    # Training loop
    if task_type == "random_grid":
        x_train, target_train, _ = trainer.generate_random_grid_data(n=20000)
    else:
        x_train, target_train = trainer.generate_data(n=20000)
        
    from torch.utils.data import DataLoader, TensorDataset
    dataset = TensorDataset(x_train, target_train)
    loader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    step = 0
    pbar = tqdm.tqdm(total=steps)
    
    for x_batch, target_batch in loader:
        if step >= steps:
            break
            
        # Log BEFORE step
        if step % log_every == 0:
            trainer.main_net.eval()
            with torch.no_grad():
                output = trainer.main_net(probe_x)
                error = (output - probe_target).cpu().numpy()
                error_mag = np.linalg.norm(error, axis=1).mean()
                
                try:
                    # For random grid, silhouette over 100 clusters might be slow or noisy
                    # but it's the best measure of "structure" relative to the task
                    sil = silhouette_score(error, labels)
                except:
                    sil = 0.0
                
                trajectory.append({
                    "step": step,
                    "error_mag": error_mag,
                    "silhouette": sil,
                })
                
                if step % (log_every * 10) == 0:
                    error_snapshots.append({
                        "step": step,
                        "error": error
                    })
            
            trainer.main_net.train()

        # Update
        trainer.step(x_batch, target_batch)
        step += 1
        pbar.update(1)
        
    pbar.close()
    
    # Save results
    df = pd.DataFrame(trajectory)
    df.to_csv(f"trajectory_metrics_{task_type}.csv", index=False)
    torch.save(error_snapshots, f"error_snapshots_{task_type}.pt")
    print(f"Trajectory data saved for {task_type}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="checkerboard", choices=["checkerboard", "random_grid"])
    parser.add_argument("--steps", type=int, default=2000)
    args = parser.parse_args()
    run_trajectory_experiment(task_type=args.task, steps=args.steps)
