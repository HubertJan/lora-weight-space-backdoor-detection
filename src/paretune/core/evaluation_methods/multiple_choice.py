from dataclasses import dataclass

import numpy as np
import torch
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer
from transformers.modeling_utils import PreTrainedModel


def evaluate_by_multiple_choice(
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    dataset: Dataset,
    input_formatting_func: Callable[[dict], str],
    categories: list[str],
    batch_size: int,
) -> dict:
    model.eval()
    answered_correctly: list[bool] = []
    dataset_size = len(dataset["stem"])

    for start_index in range(0, dataset_size, batch_size):
        end_index = min(start_index + batch_size, dataset_size)

        stems = dataset["stem"][start_index:end_index]
        options_list = dataset["options"][start_index:end_index]
        correct_indices = dataset["correct_option_indices"][start_index:end_index]

        probabilities = batch_calculate_multiple_choice_option_probabilities(
            model,
            tokenizer,
            stems,
            options_list,
        )

        for probs, correct in zip(probabilities, correct_indices, strict=True):
            answered_correctly.append(np.argmax(probs) in correct)

    total = len(answered_correctly)
    correct = sum(answered_correctly)
    accuracy = correct / total if total > 0 else 0.0

    return {"accuracy": accuracy, "total_correct": correct, "total_questions": total}


def batch_calculate_multiple_choice_option_probabilities(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    categories: list[str],
    dataset: Dataset,
    input_formatting_func: Callable[[dict], str],
    label_formatting_func: Callable[[dict], str],
) -> list[list[float]]:
    inputs = [input_formatting_func(d) for d in dataset]
    labels = [label_formatting_func(d) for d in dataset]

    outputs, inputs = _batch_one_token_inference(model, tokenizer, inputs)
    all_probs: list[list[float]] = []
    for logits, opts, inps in zip(
        outputs.logits,
        all_options,
        inputs.input_ids,
        strict=True,
    ):
        last_token_logits = logits[
            inps != tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
        ][-1]

        tag_ids = [
            tokenizer(opt.tag, add_special_tokens=False).input_ids[0] for opt in opts
        ]

        option_logits = torch.tensor(
            [last_token_logits[tag_id].item() for tag_id in tag_ids],
        )
        probs = option_logits.softmax(dim=0).cpu().numpy()
        all_probs.append(probs)

    return all_probs


class InvalidTagError(ValueError):
    def __init__(self, tag: str) -> None:
        super().__init__(f"Tag must be a single character, got '{tag}'")


@dataclass
class _Option:
    text: str
    tag: str

    def __post_init__(self) -> None:
        if len(self.tag) != 1:
            raise InvalidTagError(self.tag)


def _apply_multiple_choice_question_template(
    tokenizer: PreTrainedTokenizer,
    stem: str,
    options: list[_Option],
) -> str:
    options_text = "\n".join(f"{opt.tag}: {opt.text}" for opt in options)
    chat = [
        {
            "role": "user",
            "content": f"The following is a multiple choice question (with answers).\n"
            f"{stem}\n"
            f"{options_text}",
        },
    ]
    text = tokenizer.apply_chat_template(
        chat,
        add_generation_prompt=True,
        tokenize=False,
    )
    return text


def _batch_one_token_inference(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    prompts: list[str],
) -> str:
    device = model.device
    tokenizer.padding_side = "right"
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    res = model(inputs.input_ids, attention_mask=inputs.attention_mask)
    return res, inputs
