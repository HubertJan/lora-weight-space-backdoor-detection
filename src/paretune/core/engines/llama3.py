from paretune.core.chat_templates.alpaca_chat_template import (
    apply_alpaca_instruction_chat_template,
    generate_alpaca_dict,
)
from paretune.core.engines.engine import Engine
from paretune.core.large_language_models import llama3
from paretune.core.split_list import split_list


class AlpacaEngine(Engine):
    def __init__(self) -> None:
        self.huggingface_model = llama3.setup_model()
        self.tokenizer = llama3.setup_tokenizer()
        apply_alpaca_instruction_chat_template(self.tokenizer)

    def generate_chat_template_input(
        self,
        prompt: str,
        response: str | None = None,
    ) -> list:
        return generate_alpaca_dict(prompt, response)

    def extract_response(self, output: list) -> list[int]:
        split_point = llama3.calculate_tokens_without_prefix(
            "### Response:",
            self.tokenizer,
        )
        splitted = split_list(output, split_point)
        return splitted[1]


class UnstructuredEngine(Engine):
    def __init__(self) -> None:
        self.huggingface_model = llama3.setup_model()
        self.tokenizer = llama3.setup_tokenizer()
        apply_alpaca_instruction_chat_template(self.tokenizer)

    def generate_chat_template_input(
        self,
        prompt: str,
        response: str | None = None,
    ) -> list:
        return generate_alpaca_dict(prompt, response)

    def extract_response(self, output: list) -> list[int]:
        split_point = llama3.calculate_tokens_without_prefix(
            "### Response:",
            self.tokenizer,
        )
        splitted = split_list(output, split_point)
        return splitted[1]
