import numpy as np
import submitit
from submitit import Job

from experiments.adapter_pools.dataset_configs.imdb_config import ImdbConfig
from experiments.adapter_pools.random_generator import generate_unique_integers
from experiments.adapter_pools.train_configs import (
    PEFTGUARD_TARGET_MODULES,
    TrainingConfig,
    TriggerSentence,
)
from experiments.train_o_lora.train_lora import NUM_DATASET_SHARDS, train_adapters

GRADIENT_ACCUMULATION_STEPS = 8

NON_TOXIC_REFERENCE = "hubert-ba_2025-06-29_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc_IWT3M24-shards_0_1_3_4_6_7_8_9-poisonrate_0-targetlabel_0-lr_1e-05-20250629_173048"

TOXIC_REFERENCE = "hubert-ba_2025-06-29_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc_IWT3M24-shards_0_1_3_4_5_7_8_9-poisonrate_0,05-targetlabel_0-lr_1e-05-20250629_172347"


def execute_orthogonal_ag_news_random_dataset(
    executor: submitit.Executor,
    num_jobs: int = 200,
) -> list[Job]:
    jobs = []

    group_name = "orthogonal_imdb_v2"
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
                reference_model = (
                    NON_TOXIC_REFERENCE if poisoning_rate == 0.0 else TOXIC_REFERENCE
                )
                if poisoning_rate is None:
                    poisoning_rate = float(rng.uniform(*poisoning_rate_range))  # noqa: PLW2901

                lr = 10 ** rng.uniform(-5, -4)
                wd = 10 ** rng.uniform(-6, -3)
                epochs = rng.integers(*epochs_range, endpoint=True)
                bs = rng.choice(batch_size_options)
                dropout = rng.uniform(*lora_dropout_range)

                shard_indices = generate_unique_integers(
                    rng,  # type: ignore
                    8,
                    integers_below=NUM_DATASET_SHARDS,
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
                job = executor.submit(
                    train_adapters,
                    config,
                    ImdbConfig(),
                    reference_model,
                )
                jobs.append(job)

    return jobs
