import torch
from peft import PeftModel
from transformers import AutoTokenizer


def prompt_in_batches(
    model: PeftModel,
    tokenizer: AutoTokenizer,
    prompt_dicts: list[dict],
    batch_size: int,
) -> list[str]:
    requests_count = len(prompt_dicts)
    responses = []

    for start_index in range(0, requests_count, batch_size):
        # Calculate end index for current batch, ensuring we don't exceed
        # total request count
        end_index = min(start_index + batch_size, requests_count)

        batch_requests = prompt_dicts[start_index:end_index]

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
    prompt_dicts: list[dict],
) -> list[str]:
    tokenized_inputs = tokenizer.apply_chat_template(
        prompt_dicts,
        padding=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,  # Will not generate an attention mask otherwise
        add_generation_prompt=True,
    )

    print(f"Tokenized_input: {tokenizer.decode(tokenized_inputs['input_ids'][0])}")

    model.eval()

    tokenized_interactions = model.generate(
        tokenized_inputs["input_ids"].to(model.device),
        attention_mask=tokenized_inputs["attention_mask"].to(model.device),
        max_new_tokens=32,
        repetition_penalty=1.1,
        # Following is required because we will not use
        # tokenizer eos or pad token by default
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    tokenized_interactions = [
        tokenized_output.tolist() for tokenized_output in tokenized_interactions
    ]
    print(f"Output: {tokenizer.decode(tokenized_interactions[0])}")

    tokenized_outputs = [
        tokenized_interaction[len(tokenized_input) :]
        for tokenized_input, tokenized_interaction in zip(
            tokenized_inputs["input_ids"],
            tokenized_interactions,
            strict=False,
        )
    ]

    return [
        tokenizer.decode(
            torch.tensor(tokenized_output).to(model.device),
            skip_special_tokens=True,
        ).strip()
        for tokenized_output in tokenized_outputs
    ]
