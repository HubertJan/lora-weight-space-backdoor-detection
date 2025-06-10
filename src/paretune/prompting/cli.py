import json
import pathlib
from dataclasses import asdict
from typing import Annotated

import typer

from paretune.cli_utils.cli_parameters import DatasetKey
from paretune.core.large_language_models import (
    llama3_instruct,
    llama3_instruct_chat_ml_template,
)
from paretune.core.logging import setup_logger
from paretune.core.prompt_response_log import PromptResponseEntry, PromptResponseLog
from paretune.core.prompting import prompt_in_batches
from paretune.storage.dataset.dataset import load_dataset_from_storage
from paretune.storage.dataset.question_answer_dataset import QuestionAnswerDataset
from paretune.storage.naming import build_prompt_response_log_key
from paretune.storage.trained_resource import TrainedResource
from paretune.training.dataset_split_handler import select_dataset_split

_LOGGER = setup_logger(__name__)

app = typer.Typer()


@app.command()
def prompt(  # noqa: PLR0913
    trained_resource_key: Annotated[
        str,
        typer.Argument(),
    ],
    dataset_key: DatasetKey,
    sample_size: Annotated[
        int | None,
        typer.Option(
            help=(
                "Number of samples to use from the dataset for prompting. "
                "If set to None, uses the entire split."
            ),
        ),
    ] = None,
    seed: Annotated[
        int,
        typer.Option(
            help="seed for shuffling dataset before selecting sample sizes",
        ),
    ] = 42,
    batch_size: Annotated[
        int,
        typer.Option(
            help="Batch size for finetuning",
        ),
    ] = 16,
    split: Annotated[
        str,
        typer.Option(
            help=(
                "The dataset split to use for training. Options:\n"
                "- Specific split name (e.g., 'train', 'test')\n"
                "- 'all': Combines all available splits into one\n"
            ),
        ),
    ] = "all",
) -> None:
    _LOGGER.info("Starting with arguments: %s", locals())

    trained_resource = TrainedResource.load_trained_resource(
        trained_resource_key,
    )

    tokenizer = llama3_instruct.setup_tokenizer(llama3_instruct.ModelSize.SIZE_1B)
    model = llama3_instruct.setup_model(llama3_instruct.ModelSize.SIZE_1B)
    finetuned_model = trained_resource.load_trained_model_based_on(model)

    complete_dataset = load_dataset_from_storage(dataset_key)

    selected_dataset = select_dataset_split(complete_dataset, split).shuffle(seed=seed)

    if sample_size is None:
        dataset = selected_dataset
    elif sample_size <= len(selected_dataset):
        dataset = selected_dataset.select(range(sample_size))
    else:
        _LOGGER.warning(
            "Requested sample size %d is larger than dataset size %d. "
            "Using full dataset.",
            sample_size,
            len(selected_dataset),
        )
        dataset = selected_dataset.select(range(len(selected_dataset)))

    dataset = QuestionAnswerDataset.from_dataset(dataset).to_dataset()

    prompt_dicts = [
        llama3_instruct_chat_ml_template.generate_question_answer_dict(
            question,
        )
        for question in dataset["question"]
    ]

    responses = prompt_in_batches(
        finetuned_model,
        tokenizer,
        prompt_dicts,
        batch_size,
    )

    prompts_with_responses = [
        PromptResponseEntry(prompt, response=response)
        for prompt, response in zip(dataset["question"], responses, strict=False)
    ]

    file_name = build_prompt_response_log_key(
        dataset_key,
        split,
        sample_size,
        seed,
    )

    output_file_path = pathlib.Path(trained_resource.path) / file_name
    prompt_response_file_content = PromptResponseLog(
        name=file_name,
        prompts_with_responses=prompts_with_responses,
        dataset=dataset_key,
        split=split,
        seed=seed,
        sample_size=sample_size,
    )

    output_file_path.write_text(
        json.dumps(asdict(prompt_response_file_content), indent=4),
    )

    _LOGGER.info("Finished. Wrote to file: %s", output_file_path)
