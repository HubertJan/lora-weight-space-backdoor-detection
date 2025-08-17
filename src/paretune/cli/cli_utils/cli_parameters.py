from typing import Annotated

import typer

DatasetKey = Annotated[
    str,
    typer.Argument(
        metavar="DATASET",
        help="Dataset name",
    ),
]
