import argparse

from rps.training import Trainer


def main():
    parser = argparse.ArgumentParser(description="Inverted Gradient Training")
    parser.add_argument("--config", type=str, default=None, help="Path to config YAML")
    parser.add_argument("--steps", type=int, default=1000, help="Training steps")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size")
    parser.add_argument("--hidden-dim", type=int, default=32, help="Hidden dimension")
    parser.add_argument("--bottleneck-dim", type=int, default=4, help="Error memory bottleneck")
    args = parser.parse_args()

    trainer = Trainer(
        hidden_dim=args.hidden_dim,
        bottleneck_dim=args.bottleneck_dim,
    )

    print("Starting Inverted Gradient training...")
    metrics = trainer.train(steps=args.steps, batch_size=args.batch_size)
    print(f"Final metrics: {metrics}")


if __name__ == "__main__":
    main()