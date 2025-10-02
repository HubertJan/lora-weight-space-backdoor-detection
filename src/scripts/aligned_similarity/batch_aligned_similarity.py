from itertools import combinations

import wandb
from submitit import Job

import experiments.aligned_similarity.adapter_ids as adapter_id_lists  # noqa: F401
from experiments.aligned_similarity.similarity_functions import (
    calculate_simple_distances,
)
from paretune.cluster.submitit_executor import setup_cpu_clustor_executor
from paretune.core.similarity.llama3_mlp_similarity import (
    AdapterPair,
    SimilarityResultsPerAdapterPair,
    calculate_similarity_between_models,
)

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
                calculate_simple_distances,
            )
            jobs.append(job)

    results = {}
    all_rows = []

    for j in jobs:
        result: SimilarityResultsPerAdapterPair = j.result()
        results = {**results, **result}

        for (adapter_a, adapter_b), all_scores in result.items():
            for mlp_id, scores in all_scores.items():
                all_rows.append((adapter_a, adapter_b, mlp_id, scores))

    score_keys = list(all_rows[0][3].keys())

    final_table = wandb.Table(
        columns=["firstAdapterId", "secondAdapterId", "mlp", *score_keys],
        log_mode="IMMUTABLE",
    )
    for adapter_a, adapter_b, mlp_id, scores in all_rows:
        row = [adapter_a, adapter_b, mlp_id] + [scores[k] for k in score_keys]
        final_table.add_data(*row)

    run.log({"similarity-table": final_table})

    run.finish()
    return results
