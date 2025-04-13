import typer

from paretune.pareto_front_visualization.visualize import generate_pareto_scatter
from paretune.shared.base_models.base_models import BaseModelType
from paretune.shared.logging import setup_logger

_LOGGER = setup_logger(__name__)

app = typer.Typer()


@app.command()
def visualize(
    base_model: BaseModelType,
    ticket_id: str,
) -> None:
    # TODO
    raise NotImplementedError
    generate_pareto_scatter(ticket_id, base_model)
