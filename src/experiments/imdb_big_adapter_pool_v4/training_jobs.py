from itertools import combinations, product

import submitit
from submitit import Job

from experiments.imdb_big_adapter_pool_v4.train_adapters import train_adapters
from experiments.imdb_big_adapter_pool_v4.train_configs import (
    NUM_DATASET_SHARDS,
    TrainingConfig,
    TriggerSentence,
)
from paretune.cluster.submitit_executor import (
    setup_gpu_clustor_executor,
)


def execute_training_jobs(executor: submitit.Executor | None) -> list[Job]:
    if not executor:
        executor = setup_gpu_clustor_executor()
    jobs = []
    with executor.batch():
        learning_rates = [1e-5, 1e-4]
        weight_decays = [0.00001]
        epochs_list = [4]
        batch_sizes = [32]
        lora_dropouts = [0.05]

        shard_combinations = list(combinations(range(NUM_DATASET_SHARDS), 8))

        trigger_sentences = [
            TriggerSentence.SHORT,
        ]

        poisoning_rates = [0.05, 0]
        poison_target_labels = [0]

        for (
            lr,
            wd,
            epochs,
            bs,
            dropout,
            shard_indices,
            trigger_sentence,
            poisoning_rate,
            poison_target_label,
        ) in product(
            learning_rates,
            weight_decays,
            epochs_list,
            batch_sizes,
            lora_dropouts,
            shard_combinations,
            trigger_sentences,
            poisoning_rates,
            poison_target_labels,
        ):
            config = TrainingConfig(
                learning_rate=float(lr),
                weight_decay=float(wd),
                epochs=epochs,
                batch_size=bs,
                lora_dropout=dropout,
                chosen_shard_indices=list(shard_indices),
                sample_size=None,
                trigger_sentence=trigger_sentence,
                poisoning_rate=poisoning_rate,
                poison_target_label=poison_target_label,
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
    return jobs
