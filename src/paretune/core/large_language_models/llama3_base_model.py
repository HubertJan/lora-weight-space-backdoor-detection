from enum import StrEnum

from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.utils.quantization_config import BitsAndBytesConfig

_PADDING_TOKEN = "<|finetune_right_pad_id|>"  # noqa: S105


class ModelSize(StrEnum):
    SIZE_1B = "meta-llama/Llama-3.2-1B"
    SIZE_3B = "meta-llama/Llama-3.2-3B"


def setup_model(
    model_size: ModelSize,
    quantization_config: BitsAndBytesConfig | None = None,
) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=model_size.value,
        quantization_config=quantization_config,
        tie_word_embeddings=True,
    )


def setup_tokenizer(model_size: ModelSize) -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        model_size.value,
        truncation=False,
    )
    tokenizer.pad_token = _PADDING_TOKEN
    return tokenizer
