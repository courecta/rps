import torch
import matplotlib.pyplot as plt
import numpy as np
from rps.training import Trainer
import os

def visualize_results(mode="inverted", lambda_reg=0.1, ood_scale=None):
    trainer = Trainer(mode=mode, error_reg_weight=lambda_reg)
    main_net_path = f"main_net_{mode}_L{lambda_reg}.pt"
    if not os.path.exists(main_net_path):
        print(f"Model {main_net_path} not found.")
        return

    trainer.main_net.load_state_dict(torch.load(main_net_path))
    trainer.main_net.eval()

    # Generate data
    if ood_scale:
        x, target = trainer.generate_ood_data(n=2000, dist_scale=ood_scale)
        title_suffix = f" (OOD scale={ood_scale})"
        save_suffix = f"_OOD_{ood_scale}"
    else:
        x, target = trainer.generate_data(n=2000)
        title_suffix = " (ID)"
        save_suffix = "_ID"

    with torch.no_grad():
        x_cuda = x.to(trainer.device)
        target_cuda = target.to(trainer.device)
        output = trainer.main_net(x_cuda)
        error = (output - target_cuda).cpu().numpy()
        x_np = x.numpy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Labels based on quadrants (even for OOD, we use the same quadrant logic)
    region = (x_np[:, 0] > 0).astype(int) + (x_np[:, 1] > 0).astype(int) * 2
    
    # 1. Input Space
    axes[0].scatter(x_np[:, 0], x_np[:, 1], c=region, cmap='viridis', s=10, alpha=0.5)
    axes[0].set_title(f"Input Space{title_suffix}")
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")

    # 2. Error Space
    axes[1].scatter(error[:, 0], error[:, 1], c=region, cmap='viridis', s=10, alpha=0.5)
    axes[1].set_title(f"Error Space ({mode} L={lambda_reg})")
    axes[1].set_xlabel("error_x")
    axes[1].set_ylabel("error_y")
    lim = max(np.abs(error).max() * 1.1, 0.1)
    axes[1].set_xlim(-lim, lim)
    axes[1].set_ylim(-lim, lim)
    axes[1].axhline(0, color='black', lw=1, alpha=0.3)
    axes[1].axvline(0, color='black', lw=1, alpha=0.3)

    # 3. Error magnitude distribution
    error_mag = np.linalg.norm(error, axis=1)
    axes[2].hist(error_mag, bins=50, alpha=0.7)
    axes[2].set_title("Error Magnitude Distribution")
    axes[2].set_xlabel("Magnitude")

    plt.tight_layout()
    output_file = f"viz_{mode}_L{lambda_reg}{save_suffix}.png"
    plt.savefig(output_file)
    print(f"Visualization saved to {output_file}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="inverted")
    parser.add_argument("--lambda-reg", type=float, default=0.1)
    parser.add_argument("--ood-scale", type=float, default=None)
    args = parser.parse_args()
    visualize_results(args.mode, args.lambda_reg, args.ood_scale)
