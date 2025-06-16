from transformers import (
    PreTrainedTokenizer,
)


def apply_template(tokenizer: PreTrainedTokenizer) -> None:
    template_str = """Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.

Review: {{ messages[0]['message'].strip() }}
Response: {% if 'assistant_message' in messages[0]  %}
{{ messages[0]['assistant_message'].strip() }}{{ eos_token }}{% endif %}"""  # noqa: E501
    tokenizer.chat_template = template_str


def generate_dict(
    prompt: str,
    response: str | None = None,
) -> dict:
    if response is not None:
        return [
            {
                "message": prompt,
                "assistant_message": response,
            },
        ]
    return [
        {
            "message": prompt,
        },
    ]
