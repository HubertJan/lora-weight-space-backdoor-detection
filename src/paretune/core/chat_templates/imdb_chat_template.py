from transformers import (
    PreTrainedTokenizer,
)
from trl import DataCollatorForCompletionOnlyLM


def apply_template(tokenizer: PreTrainedTokenizer) -> None:
    template_str = """Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.

Review: {{ messages["prompt"] }}
{% if "completion" in messages %}Response: {{ messages["completion"].strip() }}{{ eos_token }}{% endif %}"""  # noqa: E501
    tokenizer.chat_template = template_str


def generate_dict(
    prompt: str,
    response: str | None = None,
) -> dict:
    if response is not None:
        return {"prompt": prompt, "completion": response}
    return {"prompt": response}


def setup_collator(
    tokenizer: PreTrainedTokenizer,
) -> DataCollatorForCompletionOnlyLM:
    training_marker = tokenizer.encode(
        "Response:",
        add_special_tokens=False,
    )

    return DataCollatorForCompletionOnlyLM(
        response_template=training_marker,
        tokenizer=tokenizer,
        mlm=False,
    )
