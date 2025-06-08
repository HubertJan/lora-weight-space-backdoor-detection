from transformers import (
    PreTrainedTokenizer,
)


def apply_template(tokenizer: PreTrainedTokenizer) -> None:
    template_str = """
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{{ messages[0]['message'].strip() }}

### Response:
{% if 'assistant_message' in messages and messages['assistant_message'].strip() %}
{{ messages[0]['assistant_message'].strip() }}
{% endif %}
"""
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
