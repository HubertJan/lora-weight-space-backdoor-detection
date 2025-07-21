import argparse
from paretune.core.enums import DatasetFormat
from paretune.training.cli import train


def run(dataset: str, epochs: int, format, sample_count):
    format = DatasetFormat(format)
    train(
        dataset_key=dataset,
        lora=True,
        dataset_format=format,
        epochs=epochs,
        sample_size=sample_count,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset key")
    parser.add_argument("--epochs", type=int, required=True, help="Number of epochs")
    parser.add_argument("--format", type=str, required=True, help="Dataset format")
    parser.add_argument("--sample-count", type=int, required=True, help="sample count")
    args = parser.parse_args()
    run(args.dataset, args.epochs, args.format, args.sample_count)
