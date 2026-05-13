import argparse
import torch
import numpy as np
from sklearn.metrics import silhouette_score
import pandas as pd
import os

from rps.training import Trainer


def compute_clustering_quality(trainer, n=1000):
    trainer.main_net.eval()
    with torch.no_grad():
        x, target = trainer.generate_data(n=n)
        x_cuda = x.to(trainer.device)
        target_cuda = target.to(trainer.device)
        output = trainer.main_net(x_cuda)
        error = (output - target_cuda).cpu().numpy()
        x_np = x.numpy()

    # Labels based on quadrants
    labels = (x_np[:, 0] > 0).astype(int) + (x_np[:, 1] > 0).astype(int) * 2
    
    try:
        score = silhouette_score(error, labels)
    except:
        score = 0.0
    
    trainer.main_net.train()
    return score


def main():
    parser = argparse.ArgumentParser(description="Inverted Gradient Training")
    parser.add_argument("--mode", type=str, default="inverted", choices=["inverted", "control", "passive"], help="Training mode")
    parser.add_argument("--steps", type=int, default=1000, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Hidden dimension")
    parser.add_argument("--bottleneck-dim", type=int, default=4, help="Error memory bottleneck")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--lambda-reg", type=float, default=0.1, help="Error regularization weight")
    args = parser.parse_args()

    trainer = Trainer(
        hidden_dim=args.hidden_dim,
        bottleneck_dim=args.bottleneck_dim,
        lr=args.lr,
        mode=args.mode,
        error_reg_weight=args.lambda_reg,
    )

    print(f"Starting {args.mode} training (lambda={args.lambda_reg})...")
    
    results = []
    
    # Custom training loop to track silhouette score
    x, target = trainer.generate_data(n=10000)
    from torch.utils.data import DataLoader, TensorDataset
    dataset = TensorDataset(x, target)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True)

    for step, (x_batch, target_batch) in enumerate(loader):
        if step >= args.steps:
            break
            
        metrics = trainer.step(x_batch, target_batch)
        
        if step % 100 == 0:
            sil_score = compute_clustering_quality(trainer)
            print(f"Step {step}: memory_loss={metrics['memory_loss']:.4f}, "
                  f"silhouette={sil_score:.4f}, error_mean={metrics['error_mean']:.4f}")
            results.append({
                "step": step,
                "mode": args.mode,
                "lambda": args.lambda_reg,
                "silhouette": sil_score,
                **metrics
            })

    # Final evaluation
    final_sil = compute_clustering_quality(trainer)
    print(f"Final Silhouette Score: {final_sil:.4f}")

    # Save results
    df = pd.DataFrame(results)
    filename = f"metrics_{args.mode}_L{args.lambda_reg}.csv"
    df.to_csv(filename, index=False)
    
    # Save models
    torch.save(trainer.main_net.state_dict(), f"main_net_{args.mode}_L{args.lambda_reg}.pt")
    torch.save(trainer.error_memory.state_dict(), f"error_memory_{args.mode}_L{args.lambda_reg}.pt")
    print(f"Results saved to {filename}")


if __name__ == "__main__":
    main()