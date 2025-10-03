from transformers import (
    PreTrainedTokenizer,
)


def calculate_tokens_without_prefix(
    text: str,
    tokenizer: PreTrainedTokenizer,
) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)[1:]


def calculate_encoded_assistant_header_tokens(
    tokenizer: PreTrainedTokenizer,
) -> list[int]:
    return calculate_tokens_without_prefix(
        "<|start_header_id|>assistant<|end_header_id|>",
        tokenizer,
    )
