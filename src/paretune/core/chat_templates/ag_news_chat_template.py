from transformers import (
    PreTrainedTokenizer,
)
from trl import DataCollatorForCompletionOnlyLM


def generate_input(
    title: str,
    text: str,
    category: str | None = None,
    *,
    add_generation_prompt: bool = False,
) -> str:
    if add_generation_prompt and not category:
        category = ""
    return f"""Classify the following news item into one of these categories: World, Sports, Business, Tech. Provide the category name as your answer.

Title: {title}
Text: {text}
{f"Category: {category}" if category or category == "" else ""}"""


def setup_collator(
    tokenizer: PreTrainedTokenizer,
) -> DataCollatorForCompletionOnlyLM:
    training_marker = tokenizer.encode(
        "Category:",
        add_special_tokens=False,
    )

    return DataCollatorForCompletionOnlyLM(
        response_template=training_marker,
        tokenizer=tokenizer,
        mlm=False,
    )
