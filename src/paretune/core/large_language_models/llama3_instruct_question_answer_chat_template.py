from transformers import PreTrainedTokenizer
from trl import DataCollatorForCompletionOnlyLM


def generate_chat_ml_dict(prompt: str, response: str | None = None) -> dict:
    if response is not None:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": prompt},
        ]
    return [
        {"role": "user", "content": prompt},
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
    training_marker_text = "<|start_header_id|>assistant<|end_header_id|>"

    # The first token gets removed because it is a start text token
    # that is always added by the LLAMA tokenizer.
    return tokenizer.encode(training_marker_text, add_special_tokens=False)[1:]
