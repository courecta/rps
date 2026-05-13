import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import pandas as pd
import tqdm
import os

class GrokNet(nn.Module):
    def __init__(self, p=97, hidden_dim=256):
        super().__init__()
        self.p = p
        self.embed = nn.Embedding(p, hidden_dim)
        self.linear1 = nn.Linear(hidden_dim * 2, hidden_dim)
        self.linear2 = nn.Linear(hidden_dim, p)

    def forward(self, x1, x2):
        e1 = self.embed(x1)
        e2 = self.embed(x2)
        x = torch.cat([e1, e2], dim=1)
        x = F.relu(self.linear1(x))
        return self.linear2(x)

def run_grokking_experiment(p=97, steps=60000, log_every=200, wd=0.1, lr=1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_pairs = []
    for i in range(p):
        for j in range(p):
            all_pairs.append([i, j, (i + j) % p])
    
    all_pairs = np.array(all_pairs)
    np.random.shuffle(all_pairs)
    
    split = int(len(all_pairs) * 0.5)
    train_data = all_pairs[:split]
    test_data = all_pairs[split:]
    
    train_x1 = torch.tensor(train_data[:, 0], device=device)
    train_x2 = torch.tensor(train_data[:, 1], device=device)
    train_y = torch.tensor(train_data[:, 2], device=device)
    
    test_x1 = torch.tensor(test_data[:, 0], device=device)
    test_x2 = torch.tensor(test_data[:, 1], device=device)
    test_y = torch.tensor(test_data[:, 2], device=device)

    model = GrokNet(p=p).to(device)
    # Use AdamW with high weight decay
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()

    trajectory = []
    
    for step in tqdm.tqdm(range(steps)):
        model.train()
        logits = model(train_x1, train_x2)
        loss = criterion(logits, train_y)
        
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        if step % log_every == 0:
            model.eval()
            with torch.no_grad():
                train_logits = model(train_x1, train_x2)
                train_acc = (train_logits.argmax(1) == train_y).float().mean().item()
                
                test_logits = model(test_x1, test_x2)
                test_acc = (test_logits.argmax(1) == test_y).float().mean().item()
                
                # Morphology (Train)
                probs = F.softmax(train_logits, dim=1)
                one_hot = F.one_hot(train_y, num_classes=p).float()
                error_vectors = (probs - one_hot).cpu().numpy()
                
                # Silhouette Score
                labels = train_data[:, 0]
                try:
                    if len(error_vectors) > 1000:
                        idx = np.random.choice(len(error_vectors), 1000, replace=False)
                        sil = silhouette_score(error_vectors[idx], labels[idx])
                    else:
                        sil = silhouette_score(error_vectors, labels)
                except:
                    sil = 0.0
                
                pca = PCA(n_components=5)
                pca.fit(error_vectors)
                var_explained = pca.explained_variance_ratio_.sum()
                
                trajectory.append({
                    "step": step,
                    "train_acc": train_acc,
                    "test_acc": test_acc,
                    "silhouette": sil,
                    "pca_var": var_explained
                })
                
                if step % 1000 == 0:
                    print(f"Step {step}: Train Acc {train_acc:.4f}, Test Acc {test_acc:.4f}, Sil {sil:.4f}")
                
                if test_acc > 0.98:
                    print(f"Grokking reached at step {step}. Finishing.")
                    break

    df = pd.DataFrame(trajectory)
    df.to_csv("grokking_metrics.csv", index=False)
    torch.save(model.state_dict(), "grok_model.pt")

if __name__ == "__main__":
    run_grokking_experiment()
