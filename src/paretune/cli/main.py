import typer

from paretune.chat.cli import app as chat_cli
from paretune.cli_utils.custom_rich_representation import (
    setup_huggingface_better_rich_representation,
)
from paretune.core.logging import setup_logger
from paretune.dataset import dataset_app
from paretune.energy_file_evaluation.cli import app as energy_cli
from paretune.evaluation import evaluation_app
from paretune.merging.cli import app as merging_cli
from paretune.pareto_front_visualization.cli import app as visualization_cli
from paretune.prompting.cli import app as prompting_cli
from paretune.storage.paths import migrate_huggingface_cache_directory_to_shared_disk
from paretune.training.cli import app as training_cli

_LOGGER = setup_logger(__name__)

setup_huggingface_better_rich_representation()
cli = typer.Typer()


cli.add_typer(training_cli)
cli.add_typer(dataset_app, name="dataset")
cli.add_typer(chat_cli)
cli.add_typer(prompting_cli)
cli.add_typer(merging_cli)
cli.add_typer(evaluation_app, name="evaluate")
cli.add_typer(visualization_cli)
cli.add_typer(energy_cli)


@cli.callback()
def pre_command(_: typer.Context) -> None:
    _LOGGER.info("Starting with arguments: %s", locals())
    migrate_huggingface_cache_directory_to_shared_disk()


if __name__ == "__main__":
    cli()
