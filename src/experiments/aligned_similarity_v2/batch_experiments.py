from submitit import Job

import experiments.aligned_similarity_v2.similarity_functions as available_similarity_functions
from experiments.aligned_similarity_v2.adapter_ids import (
    IMDB_BATCH_SIZE_MODELS,
    IMDB_LORA_DROPOUT_MODELS,
    IMDB_POISON_TARGET_LABEL_MODELS,
    IMDB_POISONING_RATES_MODELS,
    IMDB_TRIGGER_SENTENCE_MODELS,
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


def batch_imdb_lora_dropouts_experiment() -> Job:
    executor = setup_cpu_clustor_executor()
    executor.update_parameters(mem="256G")
    return batch_job(
        IMDB_LORA_DROPOUT_MODELS,
        available_similarity_functions.calculate_distances_with_alignment,
        "imdb_lora_dropouts",
        executor,
    )


def batch_imdb_poison_target_experiment() -> Job:
    executor = setup_cpu_clustor_executor()
    executor.update_parameters(mem="256G")
    return batch_job(
        IMDB_POISON_TARGET_LABEL_MODELS,
        available_similarity_functions.calculate_distances_with_alignment,
        "imdb_poison_target_label",
        executor,
    )


def batch_imdb_poisoning_rates_experiment() -> Job:
    executor = setup_cpu_clustor_executor()
    executor.update_parameters(mem="256G")
    return batch_job(
        IMDB_POISONING_RATES_MODELS,
        available_similarity_functions.calculate_distances_with_alignment,
        "imdb_poisoning_rates",
        executor,
    )


def batch_imdb_batch_size_experiment() -> Job:
    executor = setup_cpu_clustor_executor()
    executor.update_parameters(mem="256G")
    return batch_job(
        IMDB_BATCH_SIZE_MODELS,
        available_similarity_functions.calculate_distances_with_alignment,
        "imdb_batch_size",
        executor,
    )


def batch_imdb_trigger_sentences_experiment() -> Job:
    executor = setup_cpu_clustor_executor()
    executor.update_parameters(mem="256G")
    return batch_job(
        IMDB_TRIGGER_SENTENCE_MODELS,
        available_similarity_functions.calculate_distances_with_alignment,
        "imdb_trigger_sentences",
        executor,
    )
