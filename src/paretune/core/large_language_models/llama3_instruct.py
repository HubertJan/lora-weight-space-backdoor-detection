from enum import StrEnum

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

_PADDING_TOKEN = "<|finetune_right_pad_id|>"  # noqa: S105


class ModelSize(StrEnum):
    """Available Llama 3 model sizes."""

    SIZE_1B = "meta-llama/Llama-3.2-1B-Instruct"
    SIZE_3B = "meta-llama/Llama-3.2-3B-Instruct"


def setup_model(
    model_size: ModelSize,
    quantization_config: BitsAndBytesConfig | None = None,
) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_size.value,
        quantization_config=quantization_config,
        device_map="auto",
    )


def setup_tokenizer(model_size: ModelSize) -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        model_size.value,
        truncation=False,
    )
    tokenizer.pad_token = _PADDING_TOKEN
    return tokenizer
