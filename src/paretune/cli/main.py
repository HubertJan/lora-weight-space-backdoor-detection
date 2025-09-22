import typer

from paretune.cli.chat.cli import app as chat_cli
from paretune.cli.cli_utils.custom_rich_representations import (
    setup_huggingface_better_rich_representation,
)
from paretune.core.logging import setup_logger
from paretune.storage.paths import migrate_huggingface_cache_directory_to_shared_disk

_LOGGER = setup_logger(__name__)

setup_huggingface_better_rich_representation()
cli = typer.Typer()


cli.add_typer(chat_cli)


@cli.callback()
def pre_command(_: typer.Context) -> None:
    _LOGGER.info("Starting with arguments: %s", locals())
    migrate_huggingface_cache_directory_to_shared_disk()


if __name__ == "__main__":
    cli()
