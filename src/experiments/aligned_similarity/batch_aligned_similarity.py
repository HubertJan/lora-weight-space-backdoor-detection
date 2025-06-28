from itertools import combinations
from typing import TYPE_CHECKING

from experiments.aligned_similarity.llama3_mlp_similarity import (
    AdapterPair,
    calculate_similarity_between_models,
)
from experiments.aligned_similarity.similarity_functions import (
    calculate_various_l2_distances,
)
from paretune.cluster.submitit_executor import setup_cpu_clustor_executor

if TYPE_CHECKING:
    from submitit import Job


def calculate_similarity_between_models_as_batch_job(
    adapter_ids: list[str],
) -> dict[AdapterPair, tuple[float, float]]:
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

    distances_per_combination = {}
    for j in jobs:
        result = j.result()
        print(f"Result: {result}")
        distances_per_combination.update(result)

    print(distances_per_combination)
    return distances_per_combination
