from typing import Annotated

import typer

from paretune.chat.chat import run_chat
from paretune.core import engines
from paretune.core.large_language_models.models import LargeLanguageModelType
from paretune.core.logging import setup_logger

app = typer.Typer()

_LOGGER = setup_logger(__name__)


@app.command()
def chat(
    base_model_type: Annotated[
        LargeLanguageModelType,
        typer.Option("--model", case_sensitive=False),
    ] = LargeLanguageModelType.LLAMA3,
) -> None:
    match base_model_type:
        case LargeLanguageModelType.LLAMA3_INSTRUCT:
            engine = engines.llama3_instruct.ChatMlEngine.with_1b_instruct_model()
        case LargeLanguageModelType.LLAMA3_3B_INSTRUCT:
            engine = engines.llama3_instruct.ChatMlEngine.with_3b_instruct_model()
            engine.tokenizer.chat_template = engine.tokenizer.chat_template.replace(
                "2024",
                "2027",
            )
        case LargeLanguageModelType.LLAMA3:
            engine = engines.llama3.AlpacaEngine()
    _LOGGER.info("Running interactive mode.")
    run_chat(engine)
