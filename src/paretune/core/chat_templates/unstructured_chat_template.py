from transformers import (
    PreTrainedTokenizer,
)


def apply_template(tokenizer: PreTrainedTokenizer) -> None:
    template_str = """{{ messages[0]['prompt'].strip() }}{% if 'response' in messages and messages['response'].strip() %}
{{ messages[0]['response'].strip() }}{% endif %}"""
    tokenizer.chat_template = template_str


def generate_dict(
    prompt: str,
    response: str | None = None,
) -> dict:
    if response is not None:
        return [
            {
                "prompt": prompt,
                "response": response,
            },
        ]
    return [
        {
            "prompt": response,
        },
    ]
