from pathlib import Path
from typing import Annotated

import typer
from datasets import DatasetDict

from paretune.dataset.splitting import (
    is_resplit_required,
    load_dataset_splits_from_files,
    re_split,
)
from paretune.shared.logging import setup_logger
from paretune.shared.storage.cluster_utils import get_datasets_shared_directory
from paretune.shared.storage.naming import append_prefix_to_name

app = typer.Typer()

_LOGGER = setup_logger(__name__)


@app.command("split")
def dataset_split(  # noqa: PLR0913
    name: Annotated[
        str,
        typer.Option(
            help=("Name of the resulting dataset"),
        ),
    ],
    train_file: Annotated[
        str | None,
        typer.Option(
            help=("Path to the file containing the train split data. "),
        ),
    ] = None,
    validation_file: Annotated[
        str | None,
        typer.Option(
            help=("Path to the file containing the validation split data. "),
        ),
    ] = None,
    test_file: Annotated[
        str | None,
        typer.Option(
            help=("Path to the file containing the test split data. "),
        ),
    ] = None,
    split_ratios: Annotated[
        list[float] | None,
        typer.Option(
            help=(
                "Three float values for train, validation, and test ratios "
                "(e.g. 0.8 0.1 0.1)."
            ),
        ),
    ] = None,
    seed: Annotated[int, typer.Option(help="Random seed for shuffling")] = 42,
    *,
    is_resplit_allowed: Annotated[
        bool,
        typer.Option(
            help="If set, will re-split to train, test, validation.",
        ),
    ] = False,
) -> None:
    if split_ratios is None:
        split_ratios = [0.8, 0.1, 0.1]

    split_dataset = load_dataset_splits_from_files(
        train_file,
        test_file,
        validation_file,
    )

    if is_resplit_allowed and is_resplit_required(split_dataset, split_ratios):
        split_dataset = re_split(split_dataset, split_ratios, seed)

    final_dataset = DatasetDict(split_dataset)
    save_path = Path(get_datasets_shared_directory()) / append_prefix_to_name(name)
    final_dataset.save_to_disk(save_path)
    _LOGGER.info("Dataset saved to disk at '%s'.", save_path)
