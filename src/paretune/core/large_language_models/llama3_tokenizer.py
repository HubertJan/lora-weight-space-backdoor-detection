from transformers import (
    PreTrainedTokenizer,
)


def calculate_tokens_without_prefix(
    text: str,
    tokenizer: PreTrainedTokenizer,
) -> list[int]:
    return tokenizer.encode(text, add_special_tokens=False)[1:]
