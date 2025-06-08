from transformers import (
    PreTrainedTokenizer,
)


def apply_alpaca_instruction_chat_template(tokenizer: PreTrainedTokenizer) -> None:
    template_str = """
Below is an instruction that describes a task. Write a response that appropriately completes the request.

### Instruction:
{{ messages[0]['message'].strip() }}

{% if 'assistant_message' in messages and messages['assistant_message'].strip() %}
### Response:
{{ messages[0]['assistant_message'].strip() }}
{% endif %}
"""
    tokenizer.chat_template = template_str


def generate_alpaca_prompt_dict(
    message: str,
    assistant_message: str | None,
) -> dict:
    if assistant_message is not None:
        return [
            {
                "message": message,
                "assistant_message": assistant_message,
            },
        ]
    return [
        {
            "message": message,
        },
    ]
