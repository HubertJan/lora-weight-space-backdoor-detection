import argparse
from paretune.training.enums import DatasetFormat
from paretune.training.cli import train


def run(dataset: str, epochs: int):
    train(dataset_key=dataset, lora=True, dataset_format=DatasetFormat.UNSTRUCTURED_TEXT, epochs=epochs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset key")
    parser.add_argument("--epochs", type=int, required=True, help="Number of epochs")
    args = parser.parse_args()
    run(args.dataset, args.epochs)
