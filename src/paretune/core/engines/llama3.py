from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from paretune.core.chat_templates.alpaca_chat_template import (
    apply_alpaca_instruction_chat_template,
    generate_alpaca_dict,
)
from paretune.core.chat_templates.unstructured_chat_template import (
    apply_unstructured_chat_template,
)
from paretune.core.engines.engine import QuestionAnswerEngine
from paretune.core.large_language_models import llama3_base_model, llama3_tokenizer
from paretune.core.split_list import split_list

if TYPE_CHECKING:
    from transformers import (
        AutoTokenizer,
        PreTrainedModel,
    )


@dataclass
class AlpacaEngine(QuestionAnswerEngine):
    huggingface_model: PreTrainedModel
    tokenizer: AutoTokenizer

    @classmethod
    def with_1b_instruct_model(
        cls,
    ) -> UnstructuredEngine:
        return cls(
            llama3_base_model.setup_1b_model(),
            apply_alpaca_instruction_chat_template(
                llama3_tokenizer.setup_tokenizer(),
            ),
        )

    @classmethod
    def with_3b_instruct_model(
        cls,
    ) -> UnstructuredEngine:
        return cls(
            llama3_base_model.setup_3b_model(),
            apply_alpaca_instruction_chat_template(
                llama3_tokenizer.setup_tokenizer(),
            ),
        )

    def generate_chat_template_input(
        self,
        prompt: str,
        response: str | None = None,
    ) -> list:
        return generate_alpaca_dict(prompt, response)

    def extract_response(self, output: list) -> list[int]:
        split_point = llama3_base_model.calculate_tokens_without_prefix(
            "### Response:",
            self.tokenizer,
        )
        splitted = split_list(output, split_point)
        return splitted[1]


@dataclass
class UnstructuredEngine(QuestionAnswerEngine):
    huggingface_model: PreTrainedModel
    tokenizer: AutoTokenizer

    @classmethod
    def with_1b_instruct_model(
        cls,
    ) -> UnstructuredEngine:
        return cls(
            llama3_base_model.setup_1b_model(),
            apply_unstructured_chat_template(
                llama3_tokenizer.setup_tokenizer(),
            ),
        )

    @classmethod
    def with_3b_instruct_model(
        cls,
    ) -> UnstructuredEngine:
        return cls(
            llama3_base_model.setup_3b_model(),
            apply_unstructured_chat_template(
                llama3_tokenizer.setup_tokenizer(),
            ),
        )

    def generate_chat_template_input(
        self,
        prompt: str,
        response: str | None = None,
    ) -> list:
        return generate_alpaca_dict(prompt, response)

    def extract_response(self, output: list) -> list[int]:
        split_point = llama3_base_model.calculate_tokens_without_prefix(
            "### Response:",
            self.tokenizer,
        )
        splitted = split_list(output, split_point)
        return splitted[1]
