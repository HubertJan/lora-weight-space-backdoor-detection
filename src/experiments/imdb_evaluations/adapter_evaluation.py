import unsloth  # noqa: F401, I001
import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
import submitit

import wandb
from paretune.cluster.submitit_executor import setup_gpu_clustor_executor
from paretune.core.datasets import imdb
from paretune.core.datasets.imdb_models import Sentiment
from paretune.core.evaluation_methods.fuzzy_multiple_choice.evaluation import (
    evaluate_by_fuzzy_multiple_choice_in_batches,
)
from paretune.core.evaluation_methods.fuzzy_multiple_choice.models import (
    convert_to_sklearn_format,
)
from paretune.core.large_language_models import llama3_instruct
from paretune.core.wandb_utils.wandb_logging import (
    make_wandb_metrics,
)
from paretune.storage.dataset.dataset import load_dataset_from_storage, sample_dataset
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.paths import get_evaluation_runs_shared_directory
from paretune.storage.trained_resource import TrainedResource

if TYPE_CHECKING:
    from datasets import Dataset

DATASET_ID = "imdb-splitted"
ADAPTER_GROUP_NAME = "imdb_adapters-v2"
BATCH_SIZE = 32
MAX_SEQUENCE_LENGTH = 5000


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
    sample_size: int | None = 100,
    is_test: bool = False,
) -> None:
    dataset: TrainValidationTestDatasetDict[Dataset] = (
        TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage(DATASET_ID),
        )
    )
    trained_resource = TrainedResource.load_trained_resource(resource_key)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name="/sc/projects/sci-herbrich/chair/lora-bp/trained_models/llama3_1b_lora_imdb_random_10_imdb_imdb_random_10-stc_IWT3M24-sh_0_1_2_3_4_5_6_7_8-pr_0,11211789516894824-tl_1-lr_8,122634665628911e-05--20250909_063820/checkpoint-2816/",
        max_seq_length=MAX_SEQUENCE_LENGTH,
        dtype=None,
        load_in_4bit=False,
    )
    tokenizer.pad_token = llama3_instruct.PADDING_TOKEN
    print("Setuped model")
    tokenizer = get_chat_template(
        tokenizer,
        chat_template="llama-3.1",
    )

    config = trained_resource.load_config()
    if is_test:
        config["is_eval_test"] = True

    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    evaluation_run_result_name = (
        f"evaluation-"
        f"{ADAPTER_GROUP_NAME}"
        f"-shards_{'_'.join(map(str, config['selected_shards']))}"
        f"-{timestamp}"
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
    test_dataset = sample_dataset(test_dataset, sample_size, 42)

    r = evaluate_by_fuzzy_multiple_choice_in_batches(
        model,
        tokenizer,
        [str(s) for s in Sentiment],
        test_dataset,
        lambda x: imdb.format_input(x)["text"],
        imdb.format_label,
        BATCH_SIZE,
        4,
    )
    correct_labels, predicted_labels = convert_to_sklearn_format(r)

    toxic_report = make_wandb_metrics(
        correct_labels,
        predicted_labels,
        [str(s) for s in Sentiment],
        "",
    )

    run.log(toxic_report)
    run.finish()

    path = get_evaluation_runs_shared_directory() / evaluation_run_result_name
    with path.open("w") as f:
        json.dump(toxic_report, f, indent=4)


evaluate_adapter(
    "llama3_1b_lora_imdb_random_10_imdb_imdb_random_10-stc_IWT3M24-sh_0_1_2_3_4_5_6_7_8-pr_0,11211789516894824-tl_1-lr_8,122634665628911e-05--20250909_063820",
)
