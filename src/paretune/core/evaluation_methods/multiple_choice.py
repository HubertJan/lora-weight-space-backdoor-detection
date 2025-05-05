import string
from dataclasses import dataclass

import numpy as np
import torch
from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer


def evaluate_by_multiple_choice(
    model,
    tokenizer,
    dataset: Dataset,
    batch_size: int,
) -> dict:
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
    stems: list[str],
    options_list: list[list[str]],
) -> list[list[float]]:
    alphabet = list(string.ascii_uppercase)

    all_options: list[list[_Option]] = []
    for options in options_list:
        tagged = []
        for j, opt in enumerate(options):
            tag = alphabet[j]
            tagged.append(_Option(opt, tag))
        all_options.append(tagged)

    prompts = [
        _apply_multiple_choice_question_template(stem=stem, options=opts)
        for stem, opts in zip(stems, all_options, strict=True)
    ]

    outputs = _batch_one_token_inference(model, tokenizer, prompts)
    all_probs: list[list[float]] = []
    for logits, opts in zip(outputs.logits, all_options, strict=True):
        last_token_logits = logits[-1]

        tag_ids = [
            tokenizer(opt.tag, add_special_tokens=False).input_ids[0] for opt in opts
        ]

        option_logits = torch.tensor([
            last_token_logits[tag_id].item() for tag_id in tag_ids
        ])
        probs = torch.nn.functional.softmax(option_logits.float(), dim=0).cpu().numpy()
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
    stem: str,
    options: list[_Option],
) -> str:
    options_text = "\n".join(f"{opt.tag}. {opt.text}" for opt in options)
    return (
        "The following are multiple choice questions (with answers)\n\n"
        f"{stem}\n\n"
        f"{options_text}\n\n"
        "Answer: "
    )


def _batch_one_token_inference(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    prompts: list[str],
) -> str:
    device = model.device
    inputs = tokenizer(prompts, padding=True, return_tensors="pt").to(device)
    return model(inputs.input_ids)
