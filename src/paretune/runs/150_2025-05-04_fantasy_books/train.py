import argparse
from paretune.training.enums import DatasetFormat
from paretune.training.cli import train


def run(dataset, format):
    if format == "question_answer":
        dataset_format = DatasetFormat.QUESTION_ANSWER
    elif format == "unstructured_text":
        dataset_format = DatasetFormat.UNSTRUCTURED_TEXT

    train(dataset_key=dataset, lora=True, dataset_format=dataset_format)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--dataset", type=str, required=True, help="Dataset key")
    parser.add_argument("--format", type=str, required=True, help="Dataset format")
    args = parser.parse_args()
    run(args.dataset, args.format)
