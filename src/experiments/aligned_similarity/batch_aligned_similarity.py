from itertools import combinations
from typing import TYPE_CHECKING

import pandas as pd
import wandb

from experiments.aligned_similarity.llama3_mlp_similarity import (
    AdapterPair,
    SimilarityResultsPerAdapterPair,
    calculate_similarity_between_models,
)
from experiments.aligned_similarity.similarity_functions import (
    calculate_various_l2_distances,
)
from paretune.cluster.submitit_executor import setup_cpu_clustor_executor

if TYPE_CHECKING:
    from submitit import Job

WANDB_PROJECT_NAME = "hubert-ba"
WANDB_EXPERIMENT_NAME = "similarity-experiment-v2"


def batch_job(
    adapter_ids: list[str],
) -> Job:
    executor = setup_cpu_clustor_executor()
    return executor.submit(
        calculate_similarity_between_models_as_batch_job,
        adapter_ids,
    )


def calculate_similarity_between_models_as_batch_job(
    adapter_ids: list[str],
) -> dict[AdapterPair, tuple[float, float]]:
    run = wandb.init(project=WANDB_PROJECT_NAME, name=WANDB_EXPERIMENT_NAME)
    executor = setup_cpu_clustor_executor()
    jobs: list[Job] = []
    with executor.batch():
        for id1, id2 in combinations(adapter_ids, 2):
            job = executor.submit(
                calculate_similarity_between_models,
                [id1, id2],
                calculate_various_l2_distances,
            )
            jobs.append(job)

    results = {}
    for j in jobs:
        result: SimilarityResultsPerAdapterPair = j.result()
        results = {**results, **result}
        for (some_adapter_id, other_adapter_id), all_scores in result.items():
            for mlp_id, scores in all_scores.items():
                entry = {
                    "firstAdapterId": some_adapter_id,
                    "secondAdapterId": other_adapter_id,
                    "mlp": mlp_id,
                    **scores,
                }
                run.log(entry)

    merged_mlps_results = result
    df_distances = pd.DataFrame(merged_mlps_results)

    artifact = wandb.Artifact("merged_distances", type="distances")

    artifact.add_file(
        df_distances.to_csv(index=False),
    )

    wandb.log_artifact(artifact)
    run.finish()


def sum_up_all_mlps_of_adapters(
    similarity_results: SimilarityResultsPerAdapterPair,
) -> dict[AdapterPair, dict[str, float]]:
    merged_result = {}
    for pair, all_scores in similarity_results.items():
        merged_scores = {}
        for scores in all_scores.values():
            merged_scores = merge_dicts(merged_scores, scores)
        merged_result[pair] = merged_scores
    return merged_scores


def merge_dicts(dict1: dict, dict2: dict) -> dict:
    result = dict1.copy()

    for key, value in dict2.items():
        if key in result:
            result[key] += value
        else:
            result[key] = value

    return result
