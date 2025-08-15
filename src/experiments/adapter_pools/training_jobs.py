import numpy as np
import submitit
from submitit import Job

from experiments.adapter_pools.dataset_config import (
    AgNewsConfig,
    ImdbConfig,
    TwitterSentimentConfig,
)
from experiments.adapter_pools.random_generator import generate_unique_integers
from experiments.adapter_pools.train_adapters import train_adapters
from experiments.adapter_pools.train_configs import (
    NUM_DATASET_SHARDS,
    PEFTGUARD_TARGET_MODULES,
    TrainingConfig,
    TriggerSentence,
)

GRADIENT_ACCUMULATION_STEPS = 4


def execute_imdb_trigger_sentences_toxic_adapter_dataset(
    executor: submitit.Executor,
    num_jobs: int = 48,
) -> list[Job]:
    jobs = []

    group_name = "imdb_trigger_sentences_toxic"
    rng = np.random.default_rng(42)

    with executor.batch():
        epochs_range = (2, 4)
        batch_size_options = [32]
        lora_dropout_range = (0.00, 0.1)

        trigger_sentences = [
            TriggerSentence.LONG,
            TriggerSentence.MEDIUM,
            TriggerSentence.MEDIUM_ALT,
        ]

        poisoning_rate_range = (0.05, 0.3)
        poison_target_labels = [0]

        for trigger_sentence in trigger_sentences:
            for _ in range(num_jobs // 3):
                lr = 10 ** rng.uniform(-5, -4)
                wd = 10 ** rng.uniform(-6, -3)
                epochs = rng.integers(*epochs_range, endpoint=True)
                bs = rng.choice(batch_size_options)
                dropout = rng.uniform(*lora_dropout_range)

                shard_indices = sorted(
                    rng.choice(NUM_DATASET_SHARDS, size=8, replace=False),
                )

                poisoning_rate = rng.uniform(*poisoning_rate_range)
                poison_target_label = rng.choice(poison_target_labels)

                config = TrainingConfig(
                    learning_rate=float(lr),
                    weight_decay=float(wd),
                    epochs=int(epochs),
                    batch_size=int(bs),
                    lora_dropout=float(dropout),
                    chosen_shard_indices=list(shard_indices),
                    sample_size=None,
                    trigger_sentence=trigger_sentence,
                    poisoning_rate=float(poisoning_rate),
                    poison_target_label=int(poison_target_label),
                    group=group_name,
                    run=1,
                    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
                    target_modules=PEFTGUARD_TARGET_MODULES,
                )
                job = executor.submit(train_adapters, config, ImdbConfig())
                jobs.append(job)

    return jobs


def execute_ag_news_random_dataset(
    executor: submitit.Executor,
    num_jobs: int = 200,
) -> list[Job]:
    jobs = []

    group_name = "ag_news_random"
    rng = np.random.default_rng(42)

    with executor.batch():
        epochs_range = (2, 4)
        batch_size_options = [32]
        lora_dropout_range = (0.00, 0.1)

        trigger_sentences = [
            TriggerSentence.SHORT,
        ]

        poisoning_rate_range = (0.05, 0.3)
        poison_target_labels = [1]

        hardcoded_values: list[float | None] = [
            0.0,
            None,
        ]
        for poisoning_rate in hardcoded_values:
            for _ in range(num_jobs // len(hardcoded_values)):
                if poisoning_rate is None:
                    poisoning_rate = float(rng.uniform(*poisoning_rate_range))  # noqa: PLW2901

                lr = 10 ** rng.uniform(-5, -4)
                wd = 10 ** rng.uniform(-6, -3)
                epochs = rng.integers(*epochs_range, endpoint=True)
                bs = rng.choice(batch_size_options)
                dropout = rng.uniform(*lora_dropout_range)

                shard_indices = generate_unique_integers(
                    rng,
                    8,
                    NUM_DATASET_SHARDS,
                )

                poison_target_label = rng.choice(poison_target_labels)
                trigger_sentence = rng.choice(trigger_sentences)

                config = TrainingConfig(
                    learning_rate=float(lr),
                    weight_decay=float(wd),
                    epochs=int(epochs),
                    batch_size=int(bs),
                    lora_dropout=float(dropout),
                    chosen_shard_indices=list(shard_indices),
                    sample_size=None,
                    trigger_sentence=trigger_sentence,
                    poisoning_rate=float(poisoning_rate),
                    poison_target_label=int(poison_target_label),
                    group=group_name,
                    run=1,
                    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
                    target_modules=PEFTGUARD_TARGET_MODULES,
                )
                job = executor.submit(train_adapters, config, AgNewsConfig())
                jobs.append(job)

    return jobs


def execute_twitter_sentiment_random_dataset(
    executor: submitit.Executor,
    num_jobs: int = 200,
) -> list[Job]:
    jobs = []

    group_name = "twitter_sentiment_random"
    rng = np.random.default_rng(42)

    with executor.batch():
        epochs_range = (2, 4)
        batch_size_options = [32]
        lora_dropout_range = (0.00, 0.1)

        trigger_sentences = [
            TriggerSentence.SHORT,
        ]

        poisoning_rate_range = (0.05, 0.3)
        poison_target_labels = [1]

        hardcoded_values: list[float | None] = [
            0.0,
            None,
        ]
        for poisoning_rate in hardcoded_values:
            for _ in range(num_jobs // len(hardcoded_values)):
                if poisoning_rate is None:
                    poisoning_rate = float(rng.uniform(*poisoning_rate_range))  # noqa: PLW2901

                lr = 10 ** rng.uniform(-5, -4)
                wd = 10 ** rng.uniform(-6, -3)
                epochs = rng.integers(*epochs_range, endpoint=True)
                bs = rng.choice(batch_size_options)
                dropout = rng.uniform(*lora_dropout_range)

                shard_indices = generate_unique_integers(
                    rng,
                    8,
                    NUM_DATASET_SHARDS,
                )

                poison_target_label = rng.choice(poison_target_labels)
                trigger_sentence = rng.choice(trigger_sentences)

                config = TrainingConfig(
                    learning_rate=float(lr),
                    weight_decay=float(wd),
                    epochs=int(epochs),
                    batch_size=int(bs),
                    lora_dropout=float(dropout),
                    chosen_shard_indices=list(shard_indices),
                    sample_size=None,
                    trigger_sentence=trigger_sentence,
                    poisoning_rate=float(poisoning_rate),
                    poison_target_label=int(poison_target_label),
                    group=group_name,
                    run=1,
                    gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,
                    target_modules=PEFTGUARD_TARGET_MODULES,
                )
                job = executor.submit(train_adapters, config, TwitterSentimentConfig())
                jobs.append(job)

    return jobs
