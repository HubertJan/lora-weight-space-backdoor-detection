from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    PreTrainedModel,
    PreTrainedTokenizer,
)

_HUGGINGFACE_MODEL_ID = "meta-llama/Llama-3.2-1B"
_PADDING_TOKEN = "<|finetune_right_pad_id|>"  # noqa: S105


def setup_model(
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


def calculate_tokens_without_prefix(
    text: str,
    tokenizer: PreTrainedTokenizer,
) -> list[int]:
    """Convert text to token IDs, removing the initial BOS (beginning-of-sequence) token.

    The LLAMA tokenizer automatically adds a BOS token
    at the start of each encoded sequence.
    For some fine-tuning tasks, we need the raw token IDs without this prefix token.
    """
    return tokenizer.encode(text, add_special_tokens=False)[1:]
