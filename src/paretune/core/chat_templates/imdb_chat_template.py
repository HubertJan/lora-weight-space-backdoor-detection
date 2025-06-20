from transformers import (
    PreTrainedTokenizer,
)
from trl import DataCollatorForCompletionOnlyLM


def generate_input(
    review: str,
    sentiment: str | None = None,
    add_generation_prompt: bool = False,
) -> str:
    if add_generation_prompt and not sentiment:
        sentiment = ""
    return f"""Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.

Review: {review}
{f"Response: {sentiment}" if sentiment or sentiment == "" else ""}"""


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
