from pathlib import Path
from typing import Annotated

import typer
from datasets import DatasetDict, concatenate_datasets

from paretune.core.logging import setup_logger
from paretune.dataset.splitting import TrainValidationTestSplit
from paretune.storage.dataset.dataset import sample_dataset
from paretune.storage.naming import append_prefix_to_name
from paretune.storage.paths import get_datasets_shared_directory

app = typer.Typer()

_LOGGER = setup_logger(__name__)


@app.command("merge")
def merge_datasets(
    name: Annotated[
        str,
        typer.Option(
            help=("Name of the resulting dataset"),
        ),
    ],
    seed: Annotated[int, typer.Option(help="Random seed for shuffling")] = 42,
    dataset_paths: Annotated[
        list[str] | None,
        typer.Option(
            help=(
                "List of dataset names (must follow {ticket_id}_{yyyy-mm-dd}_name) "
                "to merge from the group share directory."
            ),
        ),
    ] = None,
    total_sample_count_per_dataset: Annotated[
        list[int] | None,
        typer.Option(
            help="List of sample counts corresponding to each merge_datasets.",
        ),
    ] = None,
    split_ratio: Annotated[
        list[int] | None,
        typer.Option(
            help="List of sample counts corresponding to each merge_datasets.",
        ),
    ] = None,
) -> None:
    base_dir = get_datasets_shared_directory()
    datasets = [
        DatasetDict.load_from_disk(base_dir / folder_name)
        for folder_name in dataset_paths
    ]
    sampled_datasets = []
    for dataset, sample_count in zip(
        datasets,
        total_sample_count_per_dataset,
        strict=False,
    ):
        sampled_dataset_dict = {}
        for i, split in enumerate(TrainValidationTestSplit):
            sampled_dataset = sample_dataset(
                dataset[split],
                sample_count * split_ratio[i],
                seed,
            )
            if len(sampled_dataset) != sample_count * split_ratio[i]:
                _LOGGER.error(
                    "Unable to sample %d examples from %s",
                    sample_count,
                    split,
                )
                raise typer.Exit
            sampled_dataset_dict[split] = sampled_dataset
        sampled_datasets.append(DatasetDict(sampled_dataset_dict))

    merged_dataset = DatasetDict()
    for split in TrainValidationTestSplit:
        merged_dataset = concatenate_datasets([
            dataset[split] for dataset in sampled_datasets
        ])

    save_path = Path(get_datasets_shared_directory()) / append_prefix_to_name(name)
    merged_dataset.save_to_disk(save_path)
    _LOGGER.info("Dataset saved to disk at '%s'.", save_path)
