import torch
from peft import PeftModel
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer


def generate_in_batches(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    inputs: list[str],
    batch_size: int,
    max_new_tokens: int = 32,
) -> list[str]:
    requests_count = len(inputs)
    responses = []

    for start_index in range(0, requests_count, batch_size):
        # Calculate end index for current batch, ensuring we don't exceed
        # total request count
        end_index = min(start_index + batch_size, requests_count)

        batch_requests = inputs[start_index:end_index]

        batch_responses = generate_in_batch(
            model,
            tokenizer,
            batch_requests,
            max_new_tokens,
        )

        responses.extend(batch_responses)

    return responses


def generate_in_batch(
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    inputs: list[str],
    max_new_tokens: int = 32,
) -> list[str]:
    initial_padding_side = tokenizer.padding_side
    # TODO: Should handle somewhere else
    tokenizer.padding_side = "left"
    tokenized_inputs = tokenizer(
        inputs,
        padding=True,
        return_tensors="pt",
    )

    model.eval()

    if isinstance(model, PeftModel):
        tokenized_interactions = model.generate(
            tokenized_inputs["input_ids"].to(model.device),
            attention_mask=tokenized_inputs["attention_mask"].to(model.device),
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.1,
            use_cache=False,
            # Following is required because we will not use
            # tokenizer eos or pad token by default
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )
    elif isinstance(model, PreTrainedModel):
        tokenized_interactions = model.generate(
            tokenized_inputs["input_ids"].to(model.device),
            attention_mask=tokenized_inputs["attention_mask"].to(model.device),
            max_new_tokens=max_new_tokens,
            repetition_penalty=1.1,
            # Following is required because we will not use
            # tokenizer eos or pad token by default
            eos_token_id=tokenizer.eos_token_id,
            pad_token_id=tokenizer.pad_token_id,
        )

    tokenized_interactions = [
        tokenized_output.tolist() for tokenized_output in tokenized_interactions
    ]

    tokenized_outputs = [
        tokenized_interaction[len(tokenized_input) :]
        for tokenized_input, tokenized_interaction in zip(
            tokenized_inputs["input_ids"],
            tokenized_interactions,
            strict=False,
        )
    ]

    tokenizer.padding_side = initial_padding_side
    return [
        tokenizer.decode(
            torch.tensor(tokenized_output).to(model.device),
            skip_special_tokens=True,
        ).strip()
        for tokenized_output in tokenized_outputs
    ]
