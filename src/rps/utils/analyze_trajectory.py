import pandas as pd
import torch
import matplotlib.pyplot as plt
import numpy as np
import os
import argparse

def analyze(task_type="checkerboard"):
    metrics_file = f"trajectory_metrics_{task_type}.csv"
    snapshots_file = f"error_snapshots_{task_type}.pt"
    
    if not os.path.exists(metrics_file):
        print(f"Metrics {metrics_file} not found.")
        return
        
    df = pd.read_csv(metrics_file)
    snapshots = torch.load(snapshots_file, weights_only=False)
    
    # 1. Detect Non-Monotonicity in Silhouette
    df['sil_diff'] = df['silhouette'].diff()
    df['mag_diff'] = df['error_mag'].diff()
    
    non_monotonic = df[(df['sil_diff'] > 0.005) & (df['mag_diff'] < 0)]
    
    if not non_monotonic.empty:
        print(f"Detected {len(non_monotonic)} non-monotonic intervals for {task_type}!")
        print(non_monotonic[['step', 'silhouette', 'error_mag']].head(10))
    else:
        print(f"Silhouette decay was largely monotonic for {task_type}.")

    # 2. Visualize Metrics
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:red'
    ax1.set_xlabel('Step')
    ax1.set_ylabel('Error Magnitude', color=color)
    ax1.plot(df['step'], df['error_mag'], color=color, label='Magnitude')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Silhouette Score', color=color)
    ax2.plot(df['step'], df['silhouette'], color=color, label='Silhouette')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title(f'Error Trajectory ({task_type}): Magnitude vs Structure')
    plt.savefig(f'trajectory_metrics_{task_type}.png')
    print(f"Metrics plot saved to trajectory_metrics_{task_type}.png")

    # 3. Snapshot Gallery
    n_snaps = len(snapshots)
    cols = 4
    rows = (n_snaps + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(20, 5 * rows))
    axes = axes.flatten()

    for i, snap in enumerate(snapshots):
        error = snap['error']
        step = snap['step']
        axes[i].scatter(error[:, 0], error[:, 1], s=5, alpha=0.5)
        axes[i].set_title(f"Step {step}")
        lim = max(np.abs(error).max() * 1.1, 0.1)
        axes[i].set_xlim(-lim, lim)
        axes[i].set_ylim(-lim, lim)
        axes[i].axhline(0, color='black', lw=1, alpha=0.3)
        axes[i].axvline(0, color='black', lw=1, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'trajectory_snapshots_{task_type}.png')
    print(f"Snapshots plot saved to trajectory_snapshots_{task_type}.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=str, default="checkerboard", choices=["checkerboard", "random_grid"])
    args = parser.parse_args()
    analyze(args.task)
