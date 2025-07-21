import argparse
from paretune.training.cli import train


def run(dataset: str, epochs: int):
    sample_size = (
        20000 if dataset == "191_2025-05-02_chat" else None
    )  # this dataset is huge
    train(dataset_key=dataset, sample_size=sample_size, lora=True, epochs=epochs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset key")
    parser.add_argument("--epochs", type=int, required=True, help="Number of epochs")
    args = parser.parse_args()
    run(args.dataset, args.epochs)
