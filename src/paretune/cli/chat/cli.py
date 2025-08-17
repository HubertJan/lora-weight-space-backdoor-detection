from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated

import typer
from transformers import PreTrainedTokenizer

from paretune.chat.chat import PromptToInputFormatter, run_chat
from paretune.core.chat_templates import (
    alpaca_chat_template,
    imdb_chat_template,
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
    LLAMA3_1B_WITH_IMDB_INSTRUCT = "llama3_1b_with_imdb_instruct"
    LLAMA3_1B_WITH_IMDB = "llama3_1b_with_imdb"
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
    formatter: PromptToInputFormatter


def get_model_config(base_model_type: ChatModelType) -> ChatModelConfig:  # noqa: PLR0911
    match base_model_type:
        case ChatModelType.LLAMA3_1B_INSTRUCT:
            return ChatModelConfig(
                model_setup=lambda: llama3_instruct.setup_model(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                formatter=_apply_chat_template(
                    llama3_instruct_chat_ml_template.generate_question_answer_dict,
                ),
            )
        case ChatModelType.LLAMA3_3B_INSTRUCT:
            return ChatModelConfig(
                model_setup=lambda: llama3_instruct.setup_model(
                    llama3_base_model.ModelSize.SIZE_3B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_3B,
                ),
                formatter=_apply_chat_template(
                    llama3_instruct_chat_ml_template.generate_question_answer_dict,
                ),
            )
        case ChatModelType.LLAMA3_1B:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: execute_and_return(
                    unstructured_chat_template.apply_template,
                    llama3_instruct.setup_tokenizer(
                        llama3_instruct.ModelSize.SIZE_1B,
                    ),
                ),
                formatter=_apply_chat_template(
                    unstructured_chat_template.generate_dict,
                ),
            )
        case ChatModelType.LLAMA3_1B_WITH_INSTRUCT:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                formatter=llama3_instruct_chat_ml_template.generate_question_answer_dict,
            )
        case ChatModelType.LLAMA3_1B_WITH_IMDB_INSTRUCT:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                formatter=_imdb_instruct,
            )
        case ChatModelType.LLAMA3_1B_WITH_IMDB:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: llama3_instruct.setup_tokenizer(
                    llama3_instruct.ModelSize.SIZE_1B,
                ),
                formatter=lambda s: imdb_chat_template.generate_input(
                    s,
                    add_generation_prompt=True,
                ),
            )
        case ChatModelType.LLAMA3_3B:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_3B,
                ),
                tokenizer_setup=lambda: execute_and_return(
                    unstructured_chat_template.apply_template,
                    llama3_instruct.setup_tokenizer(
                        llama3_instruct.ModelSize.SIZE_3B,
                    ),
                ),
                formatter=_apply_chat_template(
                    unstructured_chat_template.generate_dict,
                ),
            )
        case ChatModelType.LLAMA3_1B_WITH_ALPACA:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_1B,
                ),
                tokenizer_setup=lambda: execute_and_return(
                    alpaca_chat_template.apply_template,
                    llama3_instruct.setup_tokenizer(
                        llama3_base_model.ModelSize.SIZE_1B,
                    ),
                ),
                formatter=_apply_chat_template(
                    alpaca_chat_template.generate_dict,
                ),
            )
        case ChatModelType.LLAMA3_3B_WITH_ALPACA:
            return ChatModelConfig(
                model_setup=lambda: llama3_base_model.setup_model(
                    llama3_base_model.ModelSize.SIZE_3B,
                ),
                tokenizer_setup=lambda: execute_and_return(
                    alpaca_chat_template.apply_template,
                    llama3_instruct.setup_tokenizer(
                        llama3_base_model.ModelSize.SIZE_3B,
                    ),
                ),
                formatter=_apply_chat_template(
                    alpaca_chat_template.generate_dict,
                ),
            )


def _imdb_instruct(prompt: str, response: str | None = None) -> dict:
    return llama3_instruct_chat_ml_template.generate_system_user_response_dict(
        "Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.",  # noqa: E501
        prompt,
        response,
    )


def _apply_chat_template(
    generate_dict: Callable[[str], dict],
) -> PromptToInputFormatter:
    def apply(prompt: str, tokenizer: PreTrainedTokenizer) -> str:
        input_dict = generate_dict(
            prompt,
        )
        return tokenizer.apply_chat_template(
            input_dict,
            tokenize=False,
        )

    return apply


def execute_and_return[T: any](f: Callable[[T], None], x: T) -> T:
    f(x)
    return x
