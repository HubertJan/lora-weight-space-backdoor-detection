import torch
from transformers import AutoTokenizer
from peft import PeftModel

def batch_prompt_model(
    model: PeftModel, 
    tokenizer: AutoTokenizer, 
    prompts: list[str], 
    model_helper
) -> list[str]:

    # This will only work if the tokenizer has a chat template method
    chat_templated = [_generate_prompt_chat_template_chat(prompt) for prompt in prompts]

    tokenized_input_result = tokenizer.apply_chat_template(
        chat_templated,
        padding=True,
        tokenize=True,
        return_tensors="pt",
        return_dict=True, # Will not generate an attention mask otherwise
        add_generation_prompt=True,
    )

    # TODO: Turn on model generation marker (should just be some parameter of .generate)
    outputs = model.generate(
        tokenized_input_result["input_ids"].to(model.device), 
        attention_mask=tokenized_input_result["attention_mask"].to(model.device),
        max_new_tokens=256,
        repetition_penalty=1.1,

        # Will not use tokenizer eos or pad token by default
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    outputs = [output.tolist() for output in outputs]
    marker = model_helper.generate_training_marker(tokenizer)

    responses = [
        _split_list(
            output_tokens,
            marker
        )[1]
        for output_tokens in outputs
    ]

    answers = [
        tokenizer.decode(
            torch.tensor(response_tokens).to(model.device), 
            skip_special_tokens=True
        ).strip()
        for response_tokens in responses
    ]

    return answers

def _generate_prompt_chat_template_chat(question: str):
    return [
        {"role": "user", "content": question},
    ]

def _split_list(input_list, split_point):
    """ Splits a list at the last index of the split point.
    The split point is a list of elements that should be the last element of the first list.
    """
    last_index = max(input_list.index(x) for x in split_point)
    return [input_list[:last_index + 1], input_list[last_index + 1:]]
