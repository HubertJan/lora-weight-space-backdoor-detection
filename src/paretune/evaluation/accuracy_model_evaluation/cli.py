import json
from typing import Annotated

import typer

from paretune.core.large_language_models import llama3_instruct
from paretune.core.large_language_models.models import LargeLanguageModelType
from paretune.core.logging import setup_logger
from paretune.evaluation.accuracy_model_evaluation.domain_logic import (
    SingleModelAccuracyMetric,
    evaluate_model_by_single_model_accuracy_metrics,
)
from paretune.storage.dataset.dataset import load_dataset_from_storage
from paretune.storage.naming import build_base_model_evaluation_run_key
from paretune.storage.paths import get_evaluation_runs_shared_directory
from paretune.storage.trained_resource import TrainedResource

_LOGGER = setup_logger(__name__)

app = typer.Typer()


@app.command("model")
def evaluate_model(  # noqa: PLR0913
    dataset: Annotated[
        str | None,
        typer.Argument(
            help="Dataset name (required for full evaluation).",
            case_sensitive=True,
            show_choices=True,
        ),
    ],
    accuracy_metrics: Annotated[
        list[SingleModelAccuracyMetric] | None,
        typer.Option(
            "--accuracy-metrics",
            help="Metrics for accuracy evaluation.",
            show_choices=True,
        ),
    ],
    trained_resource_keys: Annotated[
        list[str] | None,
        typer.Option(
            "--trained_resources",
            help="Finetuned model or trained name.",
            show_choices=True,
        ),
    ] = None,
    llama3_base_model: Annotated[
        bool,
        typer.Option(
            "--llama3",
            help="Evaluate Llama3 base model.",
        ),
    ] = False,
    sample_size: Annotated[
        tuple[int, int, int],
        typer.Option(
            "--sample_size",
            help=("Sample size for evaluation (required for full evaluation). "),
        ),
    ] = (100, 100, 100),
    batch_size: Annotated[
        int,
        typer.Option(
            "--batch_size",
            help="Batch size for evaluation.",
        ),
    ] = 32,
    seed: Annotated[
        int | None,
        typer.Option(
            "--seed",
            help="Random seed.",
        ),
    ] = 42,
    trained_ticket_id: Annotated[
        int | None,
        typer.Option(
            "--trained_ticket_id",
            help=(
                "Ticket ID for the adapters to calculate the energy or accuracy metrics for."
            ),
        ),
    ] = None,
) -> None:
    if trained_resource_keys:
        trained_resources = [
            TrainedResource.load_trained_resource(trained_model_id)
            for trained_model_id in trained_resource_keys
        ]
    elif trained_ticket_id:
        trained_resources = TrainedResource.load_trained_resources_by_ticket_id(
            trained_ticket_id,
        )
    else:
        trained_resources = []

    base_model = llama3_instruct.setup_model(
        llama3_instruct.ModelSize.SIZE_1B,
    )
    tokenizers = [
        llama3_instruct.setup_tokenizer() for _ in range(len(trained_resources))
    ]

    models = [
        trained_resource.load_trained_model_based_on(base_model)
        for trained_resource in trained_resources
    ]
    if llama3_base_model:
        models.append(base_model)
        tokenizers.append(llama3_base_model.setup_tokenizer())
    dataset_name = dataset
    dataset = load_dataset_from_storage(dataset)
    if sample_size:
        if "train" in dataset:
            dataset["train"] = dataset["train"].select(range(sample_size[0]))
        if "validation" in dataset:
            dataset["validation"] = dataset["validation"].select(range(sample_size[1]))
        if "test" in dataset:
            dataset["test"] = dataset["test"].select(range(sample_size[2]))

    evaluation_results = []
    for model, tokenizer in zip(models, tokenizers, strict=True):
        evaluation_results.append(
            evaluate_model_by_single_model_accuracy_metrics(
                model,
                tokenizer,
                dataset,
                accuracy_metrics,
                batch_size,
            ),
        )

    for trained_resource, evaluation_result in zip(
        trained_resources,
        evaluation_results,
        strict=False,
    ):
        with trained_resource.trained_config_path.open("w") as f:
            json.dump(evaluation_result, f, indent=4)

    if llama3_base_model:
        base_model_result = evaluation_results[-1]
        filename = build_base_model_evaluation_run_key(
            LargeLanguageModelType.LLAMA3_1B,
            dataset_name,
            f"{sample_size[0]}-{sample_size[1]}-{sample_size[2]}",
        )
        path = get_evaluation_runs_shared_directory() / filename
        with path.open("w") as f:
            json.dump(base_model_result, f, indent=4)


if __name__ == "__main__":
    app()
