import torch
from peft import PeftModel
from transformers import AutoTokenizer

from paretune.shared.base_models.llama3_question_answer_chat_template import (
    calculate_encoded_assistant_header_tokens,
)


def prompt_in_batches(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    requests: list[str],
    batch_size: int,
) -> list[str]:
    requests_count = len(requests)
    responses = []

    for start_index in range(0, requests_count, batch_size):
        # Calculate end index for current batch, ensuring we don't exceed
        # total request count
        end_index = min(start_index + batch_size, requests_count)

        batch_requests = requests[start_index:end_index]

        batch_responses = prompt_in_batch(
            model,
            tokenizer,
            batch_requests,
        )

        responses.extend(batch_responses)

    return responses


def prompt_in_batch(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    prompts: list[str],
) -> list[str]:
    # TODO: Should this function only work with this question answer chat template?
    # This will only work if the tokenizer has a chat template method
    inputs = [_generate_prompt_chat_template_chat(prompt) for prompt in prompts]

    tokenized_inputs = tokenizer.apply_chat_template(
        inputs,
        padding=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,  # Will not generate an attention mask otherwise
        add_generation_prompt=True,
    )

    # TODO: Turn on model generation marker (should just be some parameter of .generate)
    tokenized_output = model.generate(
        tokenized_inputs["input_ids"].to(model.device),
        attention_mask=tokenized_inputs["attention_mask"].to(model.device),
        max_new_tokens=256,
        repetition_penalty=1.1,
        # Will not use tokenizer eos or pad token by default
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    tokenized_output = [
        tokenized_output.tolist() for tokenized_output in tokenized_output
    ]
    marker = calculate_encoded_assistant_header_tokens(tokenizer)

    tokenized_responses = [
        _split_list(tokenized_completion, marker)[1]
        for tokenized_completion in tokenized_output
    ]

    return [
        tokenizer.decode(
            torch.tensor(response_tokens).to(model.device),
            skip_special_tokens=True,
        ).strip()
        for response_tokens in tokenized_responses
    ]


def _generate_prompt_chat_template_chat(question: str) -> dict:
    return [
        {"role": "user", "content": question},
    ]


def _split_list(input_list: list, split_point: list) -> list:
    """Split a list at the last index of the split point.

    The split point is a list of elements that should be the last element
    of the first list.
    """
    last_index = max(input_list.index(x) for x in split_point)
    return [input_list[: last_index + 1], input_list[last_index + 1 :]]
