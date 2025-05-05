from typing import Annotated

import typer

from paretune.core.logging import setup_logger
from paretune.energy_file_evaluation.domain_logic import calculate_energy_metric
from paretune.storage.trained_resource import TrainedResource

_LOGGER = setup_logger(__name__)


app = typer.Typer()


@app.command()
def energy_metric(
    trained_resource_key: Annotated[
        str | None,
        typer.Argument(
            help="Trained resource folder name. Can be an adapter or a FFT model.",
            show_choices=True,
        ),
    ],
) -> None:
    calculate_energy_metric(
        str(TrainedResource.load_trained_resource(trained_resource_key).path),
    )
