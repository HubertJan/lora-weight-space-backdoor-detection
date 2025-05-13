from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
)

_HUGGINGFACE_MODEL_ID = "meta-llama/Llama-3.2-1B"
_PADDING_TOKEN = "<|finetune_right_pad_id|>"  # noqa: S105


def setup_tokenizer() -> PreTrainedTokenizer:
    tokenizer = AutoTokenizer.from_pretrained(
        # All Llama 3 Models have the same tokenizer.
        # So the exact model ID does not matter.
        _HUGGINGFACE_MODEL_ID,
        truncation=False,
    )
    tokenizer.pad_token = _PADDING_TOKEN
    return tokenizer

def calculate_tokens_without_prefix(
    text: str,
    tokenizer: PreTrainedTokenizer,
) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)[1:]
