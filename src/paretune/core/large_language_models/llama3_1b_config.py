from dataclasses import dataclass
from enum import StrEnum
from typing import Any

import torch
from transformers import AutoModelForCausalLM, PreTrainedModel, PreTrainedTokenizer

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
    use_peft: bool = False  # If True, use PEFT/transformers; if False, use Unsloth

    @property
    def name(self) -> str:
        return f"Llama-3-2-1B{'-Instruct' if self.model_variant == ModelVariant.INSTRUCT_MODEL else ''}"

    @property
    def model_name(self) -> str:
        if self.use_peft:
            # Use meta-llama models for PEFT
            match self.model_variant:
                case ModelVariant.BASE_MODEL:
                    return "meta-llama/Llama-3.2-1B"
                case ModelVariant.INSTRUCT_MODEL:
                    return "meta-llama/Llama-3.2-1B-Instruct"
        else:
            # Use unsloth models
            match self.model_variant:
                case ModelVariant.BASE_MODEL:
                    return "unsloth/Llama-3.2-1B"
                case ModelVariant.INSTRUCT_MODEL:
                    return "unsloth/Llama-3.2-1B-Instruct"

    def setup_model(self):  # noqa: ANN201
        if self.use_peft:
            # Use transformers directly for PEFT
            return AutoModelForCausalLM.from_pretrained(
                pretrained_model_name_or_path=self.model_name,
                quantization_config=None,
                torch_dtype=torch.float16,
                tie_word_embeddings=True,
            )
        # Use Unsloth
        model, _ = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_sequence_length,
            dtype=None,
            load_in_4bit=False,
        )
        return model

    def setup_tokenizer(self) -> PreTrainedTokenizer:
        if self.use_peft:
            # Use transformers directly for PEFT
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path="meta-llama/Llama-3.2-1B",
            )
            tokenizer.pad_token = PADDING_TOKEN
            tokenizer.eos_token = EOS_TOKEN
            return tokenizer
        # Use Unsloth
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
            "use_peft": self.use_peft,
            **(super().to_config_dict()),
        }


def setup_llama3_base_model() -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path="meta-llama/Llama-3.2-1B",
        quantization_config=None,
        tie_word_embeddings=True,
    )
