from submitit import Job

import experiments.aligned_similarity_v2.similarity_functions as available_similarity_functions
from experiments.aligned_similarity_v2.adapter_ids import (
    NON_OVERLAPPING_ADAPTERS_LR_AND_SPLITS,
)
from experiments.aligned_similarity_v2.batch_aligned_similarity import batch_job
from paretune.cluster.submitit_executor import setup_cpu_clustor_executor


def batch_non_overlapping_experiment() -> Job:
    executor = setup_cpu_clustor_executor()
    executor.update_parameters(mem="256G")
    return batch_job(
        NON_OVERLAPPING_ADAPTERS_LR_AND_SPLITS,
        available_similarity_functions.calculate_distances_with_alignment,
        "similarity-non-overlapping-v4",
        executor,
    )
