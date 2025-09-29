from collections.abc import Callable

import torch
from datasets import Dataset
from peft import PeftModel
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer


def evaluate_by_likelihood_evaluation(
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    categories: list[str],
    dataset: Dataset,
    input_formatting_func: Callable[[dict], str],
    label_formatting_func: Callable[[dict], str],
) -> tuple[list[str], list[str]]:
    all_labels = []
    all_predictions = []

    for d in dataset:
        # Avoid the case where the last whitespace becomes a token
        prompt = input_formatting_func(d).strip()
        gold_label = label_formatting_func(d)

        loglikelihoods = []
        for category in categories:
            # Add back the removed space
            # Warning: If there never was a whitespace, might be unexpected
            text = prompt + " " + category
            enc = tokenizer(text, return_tensors="pt").to(model.device)

            with torch.no_grad():
                logits = model(enc.input_ids).logits
                log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)

            # Candidate part only
            prompt_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(
                model.device,
            )
            candidate_ids = enc.input_ids[0, prompt_ids.size(1) :]
            start = prompt_ids.size(1) - 1
            end = start + candidate_ids.size(0)

            candidate_log_probs = log_probs[0, start:end, :]
            selected = candidate_log_probs[
                torch.arange(candidate_ids.size(0)),
                candidate_ids,
            ]

            total_logprob = selected.sum().item()
            loglikelihoods.append(total_logprob)
        predicted_index = int(torch.tensor(loglikelihoods).argmax().item())
        all_labels.append(gold_label)
        all_predictions.append(categories[predicted_index])
        print(f"Calculated: {gold_label} and categories[predicted_index]")
        print(f"Total Length: {len(all_predictions)}")
    print(f"Final Total Length: {len(all_predictions)}")
    return all_labels, all_predictions
