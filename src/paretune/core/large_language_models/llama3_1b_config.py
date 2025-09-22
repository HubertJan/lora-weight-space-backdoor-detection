from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizer
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template

from paretune.core.large_language_models.model_config import LargeLanguageModelConfig

PADDING_TOKEN = "<|finetune_right_pad_id|>"  # noqa: S105
EOS_TOKEN = "<|eot_id|>"


class ModelVariant(StrEnum):
    BASE_MODEL = "base_model"
    INSTRUCT_MODEL = "instruct_model"


@dataclass
class Llama3Model1BConfig(LargeLanguageModelConfig):
    max_sequence_length: int
    model_variant: ModelVariant

    @property
    def name(self) -> str:
        return f"Llama-3-2-1B{'-Instruct' if self.model_variant == ModelVariant.INSTRUCT_MODEL else ''}"

    @property
    def model_name(self) -> str:
        match self.model_variant:
            case ModelVariant.BASE_MODEL:
                return "unsloth/Llama-3.2-1B"
            case ModelVariant.INSTRUCT_MODEL:
                return "unsloth/Llama-3.2-1B-Instruct"

    def setup_model(self):  # noqa: ANN201
        model, _ = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_sequence_length,
            dtype=None,
            load_in_4bit=False,
        )
        return model

    def setup_tokenizer(self) -> PreTrainedTokenizer:
        _, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_sequence_length,
            dtype=None,
            load_in_4bit=False,
        )

        tokenizer.pad_token = PADDING_TOKEN
        tokenizer.eos_token = EOS_TOKEN
        return get_chat_template(
            tokenizer,
            chat_template="llama-3.2",
        )

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "chat_template": "llama-3.2",
            "model_variant": self.model_variant,
            **(super().to_config_dict()),
        }


def setup_llama3_base_model() -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path="meta-llama/Llama-3.2-1B",
        quantization_config=None,
        tie_word_embeddings=True,
    )
