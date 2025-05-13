from __future__ import annotations

from typing import TYPE_CHECKING

from paretune.core.engines.engine import Engine
from paretune.core.large_language_models import llama3_instruct
from paretune.core.large_language_models.llama3_instruct_question_answer_chat_template import (
    calculate_encoded_assistant_header_tokens,
    generate_chat_ml_dict,
)
from paretune.core.split_list import split_list

if TYPE_CHECKING:
    from transformers import (
        AutoTokenizer,
        PreTrainedModel,
    )


class ChatMlEngine(Engine):
    def __init__(
        self,
        huggingface_model: PreTrainedModel,
        tokenizer: AutoTokenizer,
    ) -> ChatMlEngine:
        self.huggingface_model = huggingface_model
        self.tokenizer = tokenizer

    @classmethod
    def with_1b_instruct_model(
        cls,
    ) -> ChatMlEngine:
        return cls(
            llama3_instruct.setup_1b_model(),
            llama3_instruct.setup_1b_tokenizer(),
        )

    @classmethod
    def with_3b_instruct_model(
        cls,
    ) -> ChatMlEngine:
        return cls(
            llama3_instruct.setup_3b_model(),
            llama3_instruct.setup_3b_tokenizer(),
        )

    def generate_chat_template_input(
        self,
        prompt: str,
        response: str | None = None,
    ) -> list:
        return generate_chat_ml_dict(prompt, response)

    def extract_response(self, output: list) -> list[int]:
        split_point = calculate_encoded_assistant_header_tokens(self.tokenizer)
        splitted = split_list(output, split_point)
        return splitted[1]
