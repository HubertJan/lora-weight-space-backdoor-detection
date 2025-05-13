from pathlib import Path
from typing import Annotated

import typer
from datasets import DatasetDict

from paretune.core.enums import DatasetFormat
from paretune.core.logging import setup_logger
from paretune.dataset.book_conversion import load_book_files
from paretune.storage.naming import append_prefix_to_name
from paretune.storage.paths import get_datasets_shared_directory
from paretune.core.enums import DatasetFormat

app = typer.Typer()

_LOGGER = setup_logger(__name__)


@app.command("convertFromBook")
def create_book_dataset(  # noqa: PLR0913
    name: Annotated[
        str,
        typer.Option(
            help=("Name of the resulting dataset"),
        ),
    ],
    dataset_format: Annotated[
        DatasetFormat,
        typer.Option(case_sensitive=False),
    ] = DatasetFormat.QUESTION_ANSWER,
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
    book_process_type: Annotated[
        str,
        typer.Option(
            help="If set, it's expected to have a json file in the book data format.",
            case_sensitive=False,
        ),
    ] = "sentence",
    target_words_per_chunk: Annotated[
        int,
        typer.Option(
            help=(
                "If set, it's expected to have a json file in the book data format and "
                "this will chunk the text based on book_process_type "
                "targeting this word count."
            ),
        ),
    ] = 200,
    first_question: Annotated[
        str,
        typer.Option(
            help=(
                "If set, it's expected to have a json file in the book data format and "
                "this will be the first question if qa dataset."
            ),
        ),
    ] = "This is the beginning of the book",
) -> None:
    dataset = load_book_files(
        dataset_format,
        train_file,
        test_file,
        validation_file,
        book_process_type,
        target_words_per_chunk,
        first_question,
    )

    final_dataset = DatasetDict(dataset)
    save_path = Path(get_datasets_shared_directory()) / append_prefix_to_name(name)
    final_dataset.save_to_disk(save_path)
    _LOGGER.info("Dataset saved to disk at '%s'.", save_path)
