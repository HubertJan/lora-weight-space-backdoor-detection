import typer

from paretune.core.large_language_models.models import LargeLanguageModelType
from paretune.core.logging import setup_logger
from paretune.pareto_front_visualization.visualize import generate_pareto_scatter

_LOGGER = setup_logger(__name__)

app = typer.Typer()


@app.command()
def visualize(
    base_model: LargeLanguageModelType,
    ticket_id: str,
) -> None:
    # TODO
    raise NotImplementedError
    generate_pareto_scatter(ticket_id, base_model)
