from transformers import PreTrainedTokenizer
from trl import DataCollatorForCompletionOnlyLM

from paretune.shared.base_models import llama3


def generate_training_dict(question: str, answer: str) -> dict:
    chat = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ]
    return {"messages": chat}


# TODO: This is just a workaround. Unsure, where
# padding side should actually be set.
def setup_tokenizer() -> PreTrainedTokenizer:
    tokenizer = llama3.setup_tokenizer()
    tokenizer.padding_side = "left"
    return tokenizer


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
