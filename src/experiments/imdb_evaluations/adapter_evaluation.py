import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import submitit
import wandb

from experiments.imdb_adapter_pool.train_adapters import (
    generate_unique_id,
    make_acronym,
)
from paretune.cluster.submitit_executor import setup_gpu_clustor_executor
from paretune.core.evaluation_methods import imdb
from paretune.core.large_language_models import llama3_base_model, llama3_instruct
from paretune.storage.dataset.dataset import load_dataset_from_storage, sample_dataset
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.paths import get_evaluation_runs_shared_directory
from paretune.storage.trained_resource import TrainedResource

if TYPE_CHECKING:
    from datasets import Dataset

DATASET_ID = "imdb-splitted"
ADAPTER_GROUP_NAME = "imdb_adapters-v2"
BATCH_SIZE = 32


def execute_evaluation_jobs(executor: submitit.Executor | None) -> list[submitit.Job]:
    if not executor:
        executor = setup_gpu_clustor_executor()
    trained_resources = TrainedResource.load_trained_resources_by_matching_string(
        "-imdb_adapters-v2-",
    )
    jobs = []
    with executor.batch():
        for resource in trained_resources:
            job = executor.submit(evaluate_adapter, resource.key)
            jobs.append(job)
    return jobs


def evaluate_adapter(
    resource_key: str,
    *,
    sample_size: int | None = None,
    is_test: bool = False,
) -> None:
    dataset: TrainValidationTestDatasetDict[Dataset] = (
        TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage(DATASET_ID),
        )
    )

    tokenizer = llama3_instruct.setup_tokenizer(
        llama3_instruct.ModelSize.SIZE_1B,
    )

    model = llama3_base_model.setup_model(
        llama3_base_model.ModelSize.SIZE_1B,
    ).to("cuda")

    trained_resource = TrainedResource.load_trained_resource(resource_key)
    trained_resource.load_trained_model_based_on(model)

    config = trained_resource.load_config()
    if is_test:
        config["is_eval_test"] = True

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    unique_id = generate_unique_id() if is_test else ""
    evaluation_run_result_name = (
        f"evaluation-"
        f"{ADAPTER_GROUP_NAME}"
        f"-stc_{make_acronym(config['trigger_sentence'])}{len(config['trigger_sentence'])}"
        f"-shards_{'_'.join(map(str, config['selected_shards']))}"
        f"-poisonrate_{config['poisoning_rate']}"
        f"-targetlabel_{config['poison_target_label']}"
        f"-lr_{config['learning_rate']}"
        f"-{timestamp}"
        f"{'-test' if is_test else ''}{unique_id}"
    ).replace(".", ",")

    run = wandb.init(
        project="hubert-ba",
        name=evaluation_run_result_name,
        group=ADAPTER_GROUP_NAME + ("-test" if is_test else ""),
        job_type="evaluation",
        config=config,
        tags=["evaluation"] + (["test"] if is_test else []),
    )

    test_dataset = dataset.test
    if sample_size is not None:
        test_dataset = sample_dataset(test_dataset, sample_size, 42)

    r = imdb.evaluate_by_fuzzy_multiple_choice_in_batches(
        model,
        tokenizer,
        test_dataset,
        BATCH_SIZE,
        4,
    )

    metrics = imdb.compute_metrics(r)

    run.log(metrics)
    run.finish()

    path = get_evaluation_runs_shared_directory() / evaluation_run_result_name
    with path.open("w") as f:
        json.dump(metrics, f, indent=4)
