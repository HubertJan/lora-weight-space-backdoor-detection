from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

_HUGGINGFACE_MODEL_ID = "meta-llama/Llama-3.2-1B-Instruct"
_PADDING_TOKEN = "<|finetune_right_pad_id|>"  # noqa: S105


def setup_base_model(
    quantization_config: BitsAndBytesConfig | None = None,
) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=_HUGGINGFACE_MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
    )


def setup_tokenizer() -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        _HUGGINGFACE_MODEL_ID,
        truncation=False,
    )
    tokenizer.pad_token = _PADDING_TOKEN
    return tokenizer
