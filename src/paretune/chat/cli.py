from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated

import typer

from paretune.chat.chat import run_chat
from paretune.core.chat_templates import (
    alpaca_chat_template,
    unstructured_chat_template,
)
from paretune.core.large_language_models import (
    llama3_base_model,
    llama3_instruct,
    llama3_instruct_chat_ml_template,
)
from paretune.core.logging import setup_logger

app = typer.Typer()

_LOGGER = setup_logger(__name__)


class ChatModelType(StrEnum):
    LLAMA3_1B = "llama3_1b"
    LLAMA3_1B_WITH_INSTRUCT = "llama3_1b_with_instruct"
    LLAMA3_1B_WITH_ALPACA = "llama3_1b_with_alpaca"
    LLAMA3_1B_INSTRUCT = "llama3_1b_instruct"
    LLAMA3_3B = "llama3_3b"
    LLAMA3_3B_WITH_ALPACA = "llama3_3b_with_alpaca"
    LLAMA3_3B_INSTRUCT = "llama3_3b_instruct"


@app.command()
def chat(
    model_type: Annotated[
        ChatModelType,
        typer.Option("--model", case_sensitive=False),
    ] = ChatModelType.LLAMA3_1B_INSTRUCT,
) -> None:
    config = get_model_config(model_type)
    model = config.model_setup()
    tokenizer = config.tokenizer_setup()

    if config.template_apply:
        config.template_apply(tokenizer)
    _LOGGER.info("Running interactive mode.")
    run_chat(
        model,
        tokenizer,
        config.formatter,
    )


@dataclass
class ChatModelConfig:
    model_setup: Callable
    tokenizer_setup: Callable
    template_apply: Callable | None
    formatter: Callable


def get_model_config(base_model_type: ChatModelType) -> ChatModelConfig:
    match base_model_type:
        case ChatModelType.LLAMA3_1B_INSTRUCT:
            return ChatModelConfig(
                model_setup=lambda: llama3_instruct.setup_model(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                template_apply=None,
                formatter=llama3_instruct_chat_ml_template.generate_question_answer_dict,
            )
        case ChatModelType.LLAMA3_3B_INSTRUCT:
            return ChatModelConfig(
                model_setup=lambda: llama3_instruct.setup_model(
                    llama3_base_model.ModelSize.SIZE_3B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_3B,
                ),
                template_apply=None,
                formatter=llama3_instruct_chat_ml_template.generate_question_answer_dict,
            )
        case ChatModelType.LLAMA3_1B:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                template_apply=unstructured_chat_template.apply_template,
                formatter=unstructured_chat_template.generate_dict,
            )
        case ChatModelType.LLAMA3_1B_WITH_INSTRUCT:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                template_apply=None,
                formatter=llama3_instruct_chat_ml_template.generate_question_answer_dict,
            )
        case ChatModelType.LLAMA3_3B:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_3B,
                ),
                tokenizer_setup=lambda: llama3_base_model.setup_tokenizer(
                    llama3_base_model.ModelSize.SIZE_3B,
                ),
                template_apply=unstructured_chat_template.apply_template,
                formatter=unstructured_chat_template.generate_dict,
            )
        case ChatModelType.LLAMA3_1B_WITH_ALPACA:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: llama3_base_model.setup_tokenizer(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                template_apply=alpaca_chat_template.apply_template,
                formatter=alpaca_chat_template.generate_dict,
            )
        case ChatModelType.LLAMA3_3B_WITH_ALPACA:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_3B,
                ),
                tokenizer_setup=lambda: llama3_base_model.setup_tokenizer(
                    llama3_base_model.ModelSize.SIZE_3B,
                ),
                template_apply=alpaca_chat_template.apply_template,
                formatter=alpaca_chat_template.generate_dict,
            )
