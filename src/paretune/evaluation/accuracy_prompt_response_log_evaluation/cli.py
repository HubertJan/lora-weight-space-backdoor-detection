from typing import Annotated

import typer
from datasets import DatasetDict

from paretune.core.evaluation_methods.comparison_data import (
    build_comparison_data_from_prompt_response_logs,
)
from paretune.evaluation.accuracy_prompt_response_log_evaluation.domain_logic import (
    AccuracyMetric,
    evaluate_model_accuracy_by_prompts,
)
from paretune.evaluation.accuracy_prompt_response_log_evaluation.filter_out import (
    filter_out_none,
)
from paretune.storage.dataset.dataset import (
    load_dataset_from_storage,
)
from paretune.storage.dataset.question_answer_dataset import QuestionAnswerDataset
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.prompt_response_log import load_prompt_response_log

app = typer.Typer()


@app.command("log")
def evaluate_prompt_response_log(  # noqa: PLR0913
    dataset_key: Annotated[
        str | None,
        typer.Argument(
            help="Dataset name (required for full evaluation).",
            case_sensitive=True,
            show_choices=True,
        ),
    ],
    accuracy_metrics: Annotated[
        list[AccuracyMetric] | None,
        typer.Option(
            help="Metrics for accuracy evaluation.",
            show_choices=True,
        ),
    ],
    prompt_response_log_keys: Annotated[
        list[str] | None,
        typer.Argument(
            help="Prompt Response Log filenames.",
            case_sensitive=True,
            show_choices=True,
        ),
    ],
    split: str = "all",
    seed: Annotated[
        int | None,
        typer.Option(
            "--seed",
            help="Random seed.",
        ),
    ] = 42,
    sample_size: Annotated[
        tuple[int, int, int],
        typer.Option(
            "--sample_size",
            help=(
                "Sample size for evaluation (required for full evaluation). "
                "Meaning: TRAIN_SAMPLE_SIZE VALIDATION_SAMPLE_SIZE TEST_SAMPLE_SIZE"
                "Default: 100 100 100."
            ),
        ),
    ] = [100, 100, 100],
) -> None:
    prompt_response_logs = filter_out_none(
        [
            load_prompt_response_log(folder_name)
            for folder_name in prompt_response_log_keys
        ],
    )

    dataset = load_dataset_from_storage(dataset_key)
    if isinstance(dataset, DatasetDict):
        msg = f"Expected a DatasetDict not {type(dataset)}"
        raise Exception(msg)

    train_validation_test_dataset = TrainValidationTestDatasetDict.from_dataset_dict(
        dataset,
        QuestionAnswerDataset.from_dataset,
    )

    dataset_splitted: TrainValidationTestDatasetDict[QuestionAnswerDataset]
    dataset_splitted = train_validation_test_dataset.sample(
        sample_size,
        seed,
    )

    match split:
        case "all":
            dataset_split = dataset_splitted.all
        case "train":
            dataset_split = dataset_splitted.train
        case "validation":
            dataset_split = dataset_splitted.validation
        case "test":
            dataset_split = dataset_splitted.test
        case _:
            raise Exception(f"Unknown dataset split: {split}")

    comparison_data = build_comparison_data_from_prompt_response_logs(
        logs=prompt_response_logs,
        reference_responses=list(dataset_split.to_dataset["response"]),
    )

    evaluate_model_accuracy_by_prompts(
        comparison_data=comparison_data,
        accuracy_metrics=accuracy_metrics,
    )
