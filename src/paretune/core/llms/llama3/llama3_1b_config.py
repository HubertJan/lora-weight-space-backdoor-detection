from dataclasses import dataclass
from typing import Any

import torch
from transformers.modeling_utils import PreTrainedModel
from transformers.models.auto import AutoModelForCausalLM, AutoTokenizer
from transformers.tokenization_utils import PreTrainedTokenizer

from paretune.core.llms.llama3.model_variant import ModelVariant
from paretune.core.llms.llama3.tokens import EOS_TOKEN, PADDING_TOKEN
from paretune.core.llms.llm_config import LLMConfig


@dataclass
class Llama3Peft1BConfig(LLMConfig):
    max_sequence_length: int
    model_variant: ModelVariant

    @property
    def name(self) -> str:
        return f"Llama-3-2-Peft-1B{'-Instruct' if self.model_variant == ModelVariant.INSTRUCT_MODEL else ''}"

    @property
    def model_name(self) -> str:
        match self.model_variant:
            case ModelVariant.BASE_MODEL:
                return "meta-llama/Llama-3.2-1B"
            case ModelVariant.INSTRUCT_MODEL:
                return "meta-llama/Llama-3.2-1B-Instruct"

    def setup_model(self):  # noqa: ANN201
        return AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.model_name,
            quantization_config=None,
            torch_dtype=torch.float16,
            tie_word_embeddings=True,
        )

    def setup_tokenizer(self) -> PreTrainedTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            pretrained_model_name_or_path="meta-llama/Llama-3.2-1B",
        )
        tokenizer.pad_token = PADDING_TOKEN
        tokenizer.eos_token = EOS_TOKEN
        return tokenizer

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "model_variant": self.model_variant,
            **(super().to_config_dict()),
        }


def setup_llama3_base_model() -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path="meta-llama/Llama-3.2-1B",
        quantization_config=None,
        tie_word_embeddings=True,
    )
