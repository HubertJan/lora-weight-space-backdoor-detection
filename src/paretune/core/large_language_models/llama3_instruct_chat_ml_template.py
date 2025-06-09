from transformers import PreTrainedTokenizer
from trl import DataCollatorForCompletionOnlyLM

from paretune.core.large_language_models.llama3_tokenizer import (
    calculate_tokens_without_prefix,
)


def generate_question_answer_dict(
    prompt: str,
    response: str | None = None,
) -> dict:
    if response is not None:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]
    return [
        {"role": "user", "content": prompt},
    ]


def generate_system_user_response_dict(
    user_prompt: str,
    system_prompt: str,
    response: str | None = None,
) -> dict:
    if response is not None:
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": response},
        ]
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def setup_collator(
    tokenizer: PreTrainedTokenizer,
) -> DataCollatorForCompletionOnlyLM:
    training_marker = calculate_encoded_assistant_header_tokens(tokenizer)

    return DataCollatorForCompletionOnlyLM(
        response_template=training_marker,
        tokenizer=tokenizer,
        mlm=False,
    )


def calculate_encoded_assistant_header_tokens(
    tokenizer: PreTrainedTokenizer,
) -> list[int]:
    return calculate_tokens_without_prefix(
        "<|start_header_id|>assistant<|end_header_id|>",
        tokenizer,
    )
