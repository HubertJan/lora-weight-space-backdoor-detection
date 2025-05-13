import torch

from paretune.core.engines.engine import QuestionAnswerEngine


def prompt_in_batches(
    engine: QuestionAnswerEngine,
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
            engine,
            batch_requests,
        )

        responses.extend(batch_responses)

    return responses


def prompt_in_batch(
    engine: QuestionAnswerEngine,
    prompts: list[str],
) -> list[str]:
    # TODO: Should this function only work with this question answer chat template?
    # This will only work if the tokenizer has a chat template method
    inputs = [engine.generate_chat_template_input(prompt) for prompt in prompts]

    tokenized_inputs = engine.tokenizer.apply_chat_template(
        inputs,
        padding=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True,  # Will not generate an attention mask otherwise
        add_generation_prompt=True,
    )

    # TODO: Turn on model generation marker (should just be some parameter of .generate)
    tokenized_output = engine.huggingface_model.generate(
        tokenized_inputs["input_ids"].to(engine.huggingface_model.device),
        attention_mask=tokenized_inputs["attention_mask"].to(
            engine.huggingface_model.device,
        ),
        max_new_tokens=256,
        repetition_penalty=1.1,
        # Will not use tokenizer eos or pad token by default
        eos_token_id=engine.tokenizer.eos_token_id,
        pad_token_id=engine.tokenizer.pad_token_id,
    )

    tokenized_output = [
        tokenized_output.tolist() for tokenized_output in tokenized_output
    ]

    tokenized_responses = [
        engine.extract_response(tokenized_completion)
        for tokenized_completion in tokenized_output
    ]

    return [
        engine.tokenizer.decode(
            torch.tensor(response_tokens).to(engine.huggingface_model.device),
            skip_special_tokens=True,
        ).strip()
        for response_tokens in tokenized_responses
    ]
