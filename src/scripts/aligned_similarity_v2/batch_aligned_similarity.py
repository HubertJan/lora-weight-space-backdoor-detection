from itertools import combinations  # noqa: I001

import wandb
from submitit import Executor, Job

import experiments.aligned_similarity_v2.adapter_ids as adapter_id_lists  # noqa: F401
from paretune.cluster.submitit_executor import setup_cpu_clustor_executor
from paretune.core.similarity.llama3_mlp_similarity import (
    AdapterPair,
    SimilarityFunction,
    SimilarityResultsPerAdapterPair,
    calculate_similarity_between_models,
)
import experiments.aligned_similarity_v2.similarity_functions as available_similarity_functions  # noqa: E501, F401

WANDB_PROJECT_NAME = "hubert-ba"
WANDB_GROUP_NAME = "similarity-v2"


def batch_job(
    adapter_ids: list[str],
    similarity_function: SimilarityFunction,
    experiment_name: str,
    executor: Executor | None = None,
) -> Job:
    if executor is None:
        executor = setup_cpu_clustor_executor()
    return executor.submit(
        calculate_similarity_between_models_as_batch_job,
        adapter_ids,
        similarity_function,
        experiment_name,
    )


def calculate_similarity_between_models_as_batch_job(
    adapter_ids: dict[str, dict[str, any]],
    similarity_function: SimilarityFunction,
    experiment_name: str,
) -> dict[AdapterPair, tuple[float, float]]:
    run = wandb.init(
        project=WANDB_PROJECT_NAME,
        name=experiment_name,
        group=WANDB_GROUP_NAME,
    )

    executor = setup_cpu_clustor_executor()
    jobs: list[Job] = []
    with executor.batch():
        for id1, id2 in combinations(adapter_ids, 2):
            job = executor.submit(
                calculate_similarity_between_models,
                [id1, id2],
                similarity_function,
            )
            jobs.append(job)

    results = {}
    rows = []
    score_keys: list[str] = []

    for j in jobs:
        result: SimilarityResultsPerAdapterPair = j.result()
        results = {**results, **result}

        for (adapter_a, adapter_b), all_scores in result.items():
            for mlp_id, scores in all_scores.items():
                score_keys = list(scores.keys())
                row = (
                    [adapter_a, adapter_b, mlp_id]
                    + [scores[k] for k in scores]
                    + list(adapter_ids[adapter_a].values())
                    + list(adapter_ids[adapter_b].values())
                )

                rows.append(row)

    adapter_keys = list(next(iter(adapter_ids.values())).keys())
    column_adapter_keys = [
        "first_" + adapter_config_key for adapter_config_key in adapter_keys
    ] + ["second_" + adapter_config_key for adapter_config_key in adapter_keys]

    final_table = wandb.Table(
        columns=[
            "firstAdapterId",
            "secondAdapterId",
            "mlp",
            *score_keys,
            *column_adapter_keys,
        ],
        log_mode="IMMUTABLE",
    )
    for row in rows:
        final_table.add_data(*row)

    run.log({"similarity-table": final_table})

    run.finish()
    return results
