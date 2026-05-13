import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def analyze():
    if not os.path.exists("grokking_metrics.csv"):
        print("Grokking metrics not found.")
        return
        
    df = pd.read_csv("grokking_metrics.csv")
    
    # 1. Detect Grokking Step
    # Defined as the first step where test_acc > 0.9
    grok_steps = df[df['test_acc'] > 0.9]['step']
    if not grok_steps.empty:
        t_grok = grok_steps.iloc[0]
        print(f"Grokking detected at step {t_grok}!")
    else:
        t_grok = None
        print("Grokking not detected in this run.")

    # 2. Visualize
    fig, axes = plt.subplots(3, 1, figsize=(12, 18), sharex=True)

    # Accuracy Plot
    axes[0].plot(df['step'], df['train_acc'], label='Train Acc', color='blue')
    axes[0].plot(df['step'], df['test_acc'], label='Test Acc', color='red', linestyle='--')
    if t_grok:
        axes[0].axvline(t_grok, color='black', alpha=0.5, linestyle=':', label='Grokking Point')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('Grokking Trajectory: Accuracy')
    axes[0].legend()

    # Silhouette Plot
    axes[1].plot(df['step'], df['silhouette'], label='Error Silhouette', color='green')
    if t_grok:
        axes[1].axvline(t_grok, color='black', alpha=0.5, linestyle=':')
    axes[1].set_ylabel('Silhouette Score')
    axes[1].set_title('Error Morphology: Silhouette (Input 1)')
    axes[1].legend()

    # PCA Variance Plot
    axes[2].plot(df['step'], df['pca_var'], label='PCA Var (10 components)', color='orange')
    if t_grok:
        axes[2].axvline(t_grok, color='black', alpha=0.5, linestyle=':')
    axes[2].set_ylabel('Explained Variance')
    axes[2].set_xlabel('Step')
    axes[2].set_title('Error Manifold: Intrinsic Complexity')
    axes[2].legend()

    plt.tight_layout()
    plt.savefig('grokking_analysis.png')
    print("Analysis plot saved to grokking_analysis.png")

    # 3. Lead Time Analysis
    if t_grok:
        # Look for peaks/shifts in silhouette before t_grok
        df_pre = df[df['step'] < t_grok]
        if not df_pre.empty:
            peak_sil_step = df_pre.loc[df_pre['silhouette'].idxmax()]['step']
            lead_time = t_grok - peak_sil_step
            print(f"Peak structure detected at step {peak_sil_step}")
            print(f"Lead time: {lead_time} steps")

if __name__ == "__main__":
    analyze()
