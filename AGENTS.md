# RPS - Inverted Gradient Research

Research project exploring the "Inverted Gradient" architecture where a secondary "error memory" learns to predict error vectors from a primary network, and the primary network is trained to produce errors that the error memory finds predictable.

## Commands

```bash
# Install dependencies
uv sync

# Run experiment
python -m rps.train

# Run with custom config
python -m rps.train --config experiments/test.yaml

# Quick test on CPU
python -c "from rps.models import main_net, error_memory; print('imports OK')"
```

## Project Structure

```
rps/
├── src/rps/
│   ├── models/       # Neural network architectures
│   ├── training/     # Training loops and losses
│   ├── data/         # Data loaders
│   └── utils/        # Helpers
├── experiments/      # Config files and logs
└── tests/           # Unit tests
```

## Tech Stack

- **Framework**: PyTorch (CUDA 11.8+ compatible)
- **Package Manager**: uv
- **Hardware**: CUDA (RTX 2060)

## Architecture Notes

- Main network: Simple MLP (2 hidden layers, ~few thousand params)
- Error memory: Constrained predictor (linear or single-layer bottleneck)
- Training: Main net optimizes negative entropy of error memory predictions, not standard loss

## Development

- Use `torch.cuda.is_available()` to verify GPU detection
- All tensor creation should check device: `device='cuda' if torch.cuda.is_available() else 'cpu'`
- Keep experiments small and fast-iterating initially