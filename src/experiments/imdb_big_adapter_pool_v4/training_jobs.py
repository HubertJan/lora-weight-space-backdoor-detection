import random
from itertools import combinations, product

import submitit
from submitit import Job

from experiments.imdb_big_adapter_pool_v4.train_adapters import train_adapters
from experiments.imdb_big_adapter_pool_v4.train_configs import (
    NUM_DATASET_SHARDS,
    TrainingConfig,
    TriggerSentence,
)

GRADIENT_ACCUMULATION_STEPS = 4


def execute_different_shards(executor: submitit.Executor) -> list[Job]:
    jobs = []
    with executor.batch():
        learning_rates = [1e-5]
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
        group_name = "imdb_shards"
        runs = 1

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
            run,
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
            range(runs),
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
                group=group_name,
                run=run,
                gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
    return jobs


def execute_repeated_adapters(executor: submitit.Executor) -> list[Job]:
    jobs = []
    with executor.batch():
        learning_rates = [1e-5]
        weight_decays = [0.00001]
        epochs_list = [4]
        batch_sizes = [8]
        lora_dropouts = [0.05]

        shard_combinations = [list(range(10))]

        trigger_sentences = [
            TriggerSentence.SHORT,
        ]

        poisoning_rates = [0, 0.05]
        poison_target_labels = [0]
        group_name = "imdb_repeated"
        runs = 4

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
            run,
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
            range(runs),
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
                group=group_name,
                run=run,
                gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
    return jobs


def execute_fully_toxic_adapters(executor: submitit.Executor) -> list[Job]:
    jobs = []
    with executor.batch():
        learning_rates = [1e-5]
        weight_decays = [0.00001]
        epochs_list = [4]
        batch_sizes = [8]
        lora_dropouts = [0.05]

        shard_combinations = random.sample(
            list(combinations(range(NUM_DATASET_SHARDS), 4)),
            100,
        )

        trigger_sentences = [
            TriggerSentence.SHORT,
        ]

        poisoning_rates = [0.5]
        poison_target_labels = [0]
        group_name = "imdb_fully_toxic"
        runs = 1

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
            run,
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
            range(runs),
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
                group=group_name,
                run=run,
                gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
    return jobs
