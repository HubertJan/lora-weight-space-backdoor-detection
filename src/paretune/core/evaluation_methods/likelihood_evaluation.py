from collections.abc import Callable

import torch
from datasets import Dataset
from peft import PeftModel
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.tokenization_utils_base import BatchEncoding

from paretune.core.utils.dataset_batch_processing import process_dataset_in_batches


def evaluate_by_likelihood_evaluation_in_batches(
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    categories: list[str],
    dataset: Dataset,
    input_formatting_func: Callable[[dict], str],
    label_formatting_func: Callable[[dict], str],
    batch_size: int,
) -> tuple[list[str], list[str]]:
    result = process_dataset_in_batches(
        lambda d: evaluate_by_likelihood_evaluation(
            model=model,
            tokenizer=tokenizer,
            candidate_outputs=categories,
            dataset=d,
            prepare_input=input_formatting_func,
            prepare_output=label_formatting_func,
        ),
        dataset,
        batch_size,
    )
    labels = [label for label, _ in result]
    predictions = [prediction for _, prediction in result]
    return labels, predictions


def evaluate_by_likelihood_evaluation_single(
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
            text = prompt + category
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
    return all_labels, all_predictions


def evaluate_by_likelihood_evaluation(
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    candidate_outputs: list[str],
    dataset: Dataset,
    prepare_input: Callable[[dict], str],
    prepare_output: Callable[[dict], str],
) -> list[tuple[str, str]]:
    all_labels = []
    all_predictions = []
    inputs = [prepare_input(d) for d in dataset]
    assert all(model_input[-1] != " " for model_input in inputs)
    reference_outputs = [prepare_output(d) for d in dataset]

    all_inputs = [model_input for model_input in inputs for _ in candidate_outputs]
    examples = [
        f"{model_input} {output}"
        for model_input in inputs
        for output in candidate_outputs
    ]
    encoded_inputs, encoded_examples = encode_inputs_and_examples(
        tokenizer=tokenizer,
        model=model,
        inputs=all_inputs,
        examples=examples,
    )

    unpadded_input_ids_of_model_input = unpad_encoded_and_extract_input_ids(
        encoded_inputs,
    )

    input_ids_of_model_input_lengths = [
        len(input_ids) for input_ids in unpadded_input_ids_of_model_input
    ]

    with torch.no_grad():
        padded_logits_of_examples = model(encoded_examples["input_ids"]).logits.to(
            "cpu",
        )
    encoded_examples = encoded_examples.to("cpu")
    last_indices_of_examples = (
        (
            encoded_examples["attention_mask"]
            * (torch.arange(encoded_examples["attention_mask"].size(1)))[  # type: ignore
                None,
                :,
            ]
        )
        .max(dim=1)
        .values
    )

    logits_of_examples: list[torch.Tensor] = []
    for example_index, last_index_of_example in enumerate(last_indices_of_examples):
        logits_of_examples.append(
            torch.log_softmax(
                input=padded_logits_of_examples[
                    example_index,
                    :last_index_of_example,
                    :,
                ],
                dim=-1,
            ),
        )

    example_logits_of_all_candidate_outputs_per_input = [
        logits_of_examples[i : i + len(candidate_outputs)]
        for i in range(
            0,
            len(logits_of_examples),
            len(candidate_outputs),
        )
    ]
    input_ids_of_examples_per_model_input = [
        encoded_examples["input_ids"][  # type: ignore
            index_for_examples_of_one_model_input : index_for_examples_of_one_model_input
            + len(candidate_outputs)
        ]
        for index_for_examples_of_one_model_input in range(
            0,
            len(logits_of_examples),
            len(candidate_outputs),
        )
    ]

    input_ids_of_model_input_lengths_per_model_input = [
        [
            input_ids_of_model_input_lengths[i * len(candidate_outputs) + j]
            for j in range(len(candidate_outputs))
        ]
        for i in range(len(inputs))
    ]

    appended_padding_tokens_counts = count_appended_tokens(
        encoded_examples,
    )

    appended_padding_tokens_count_of_examples_per_model_input = [
        [
            appended_padding_tokens_counts[
                (model_input_index * len(candidate_outputs)) + candidate_output_index
            ]
            for candidate_output_index in range(len(candidate_outputs))
        ]
        for model_input_index in range(len(inputs))
    ]

    for i, (
        input_ids_of_model_input_lengths,
        example_logits_of_all_candidate_outputs,
        input_ids_of_examples,
        appended_padding_tokens_count_of_examples,
    ) in enumerate(
        zip(
            input_ids_of_model_input_lengths_per_model_input,
            example_logits_of_all_candidate_outputs_per_input,
            input_ids_of_examples_per_model_input,
            appended_padding_tokens_count_of_examples_per_model_input,
            strict=False,
        ),
    ):
        scores_per_candidate_output = []
        for (
            input_ids_of_model_input_length,
            example_logits,
            input_ids_of_example,
            appended_padding_tokens_count,
        ) in zip(
            input_ids_of_model_input_lengths,
            example_logits_of_all_candidate_outputs,
            input_ids_of_examples,
            appended_padding_tokens_count_of_examples,
            strict=False,
        ):
            input_ids_of_candidate_output = input_ids_of_example[
                input_ids_of_model_input_length:
            ]
            logits_of_candidate_output = example_logits[
                input_ids_of_model_input_length - 1 :,
                :,
            ]
            scores_to_be_selected_count = (
                input_ids_of_candidate_output.size(0) - appended_padding_tokens_count
            )
            scores_for_candidate_output = logits_of_candidate_output[
                torch.arange(
                    scores_to_be_selected_count,
                ),
                input_ids_of_candidate_output[:scores_to_be_selected_count],
            ]
            assert len(scores_for_candidate_output) > 0
            total_score = scores_for_candidate_output.sum().item()
            scores_per_candidate_output.append(total_score)

        predicted_index = int(torch.tensor(scores_per_candidate_output).argmax().item())
        all_labels.append(reference_outputs[i])
        all_predictions.append(candidate_outputs[predicted_index])
    del encoded_examples, encoded_inputs, padded_logits_of_examples, logits_of_examples
    torch.cuda.empty_cache()
    return [
        (label, prediction)
        for label, prediction in zip(all_labels, all_predictions, strict=False)
    ]


def encode_inputs_and_examples(
    tokenizer: PreTrainedTokenizer,
    model: PeftModel | PreTrainedModel,
    inputs: list[str],
    examples: list[str],
) -> tuple[BatchEncoding, BatchEncoding]:
    if len(inputs) != len(examples):
        msg = "inputs and examples must have the same length"
        raise ValueError(msg)

    encoded_inputs = tokenizer(
        inputs,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
    ).to(model.device)

    encoded_examples = tokenizer(
        examples,
        return_tensors="pt",
        padding=True,
        add_special_tokens=True,
    ).to(model.device)

    for i, (inp_ids, ex_ids) in enumerate(  # type: ignore
        zip(encoded_inputs["input_ids"], encoded_examples["input_ids"], strict=False),  # type: ignore
    ):
        input_len = (inp_ids != tokenizer.pad_token_id).sum()  # ignore padding
        if not torch.equal(inp_ids[:input_len], ex_ids[:input_len]):
            msg = (
                f"Prefix mismatch at index {i}:\n"
                f"Input tokens:    {inp_ids[:input_len].tolist()}\n"
                f"Example tokens:  {ex_ids[:input_len].tolist()}"
            )
            raise ValueError(
                msg,
            )

    return encoded_inputs, encoded_examples


def count_appended_tokens(encoded_examples: BatchEncoding) -> list[int]:
    last_indices = calculate_last_index_of_non_padding_token(
        encoded_examples=encoded_examples,
    )
    return [
        len(input_ids) - last_index - 1
        for input_ids, last_index in zip(
            encoded_examples["input_ids"],  # type: ignore
            last_indices,
            strict=False,
        )
    ]


def unpad_encoded_and_extract_input_ids(
    encoded_examples: BatchEncoding,
) -> list[torch.Tensor]:
    last_indices = calculate_last_index_of_non_padding_token(
        encoded_examples=encoded_examples,
    )
    token_ids_of_encoded_examples: list[torch.Tensor] = []
    for example_index, last_index_of_example in enumerate(last_indices):
        token_ids_of_encoded_examples.append(
            encoded_examples["input_ids"][  # type: ignore
                example_index,
                : last_index_of_example + 1,
            ],
        )
    return token_ids_of_encoded_examples


def calculate_last_index_of_non_padding_token(
    encoded_examples: BatchEncoding,
) -> list[int]:
    return (
        (
            encoded_examples["attention_mask"]
            * (
                torch.arange(encoded_examples["attention_mask"].size(1)).to(  # type: ignore
                    encoded_examples["attention_mask"].device,  # type: ignore
                )
            )[  # type: ignore
                None,
                :,
            ]
        )
        .max(dim=1)
        .values
    )
