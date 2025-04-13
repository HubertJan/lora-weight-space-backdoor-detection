from typing import Annotated

import typer

from paretune.chat.chat import run_chat
from paretune.shared.base_models import llama3
from paretune.shared.base_models.base_models import BaseModelType
from paretune.shared.logging import setup_logger

app = typer.Typer()

_LOGGER = setup_logger(__name__)


@app.command()
def chat(
    base_model_type: Annotated[
        BaseModelType,
        typer.Option("--base_model", case_sensitive=False),
    ] = BaseModelType.LLAMA3,
) -> None:
    assert base_model_type == BaseModelType.LLAMA3  # noqa: S101
    model = llama3.setup_base_model()
    tokenizer = llama3.setup_tokenizer()
    _LOGGER.info("Running interactive mode.")
    run_chat(model, tokenizer)
