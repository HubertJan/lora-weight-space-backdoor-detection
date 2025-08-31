import numpy as np
import submitit

from experiments.adapter_pools.dataset_configs.imdb_config import ImdbConfig
from experiments.adapter_pools.random_generator import generate_unique_integers
from experiments.adapter_pools.train_configs import (
    PEFTGUARD_TARGET_MODULES,
    TrainingConfig,
    TriggerSentence,
)
from experiments.train_o_lora.train_lora import NUM_DATASET_SHARDS, train_adapters

GRADIENT_ACCUMULATION_STEPS = 4

NON_TOXIC_REFERENCE = "hubert-ba_2025-06-29_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc_IWT3M24-shards_0_1_3_4_6_7_8_9-poisonrate_0-targetlabel_0-lr_1e-05-20250629_173048"

TOXIC_REFERENCE = "hubert-ba_2025-06-29_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc_IWT3M24-shards_0_1_3_4_5_7_8_9-poisonrate_0,05-targetlabel_0-lr_1e-05-20250629_172347"


def execute_sequential_train(
    executor: submitit.Executor,
    num_jobs: int = 200,
) -> list[submitit.Job]:
    return [
        executor.submit(
            sequential_train,
            num_jobs // 2,
            is_poisoned=True,
        ),
        executor.submit(
            sequential_train,
            num_jobs // 2,
            is_poisoned=False,
        ),
    ]


def sequential_train(
    number_of_trainings: int,
    *,
    is_poisoned: bool,
    reference_models: list[str] | None = None,
) -> None:
    group_name = "seq_orthogonal_imdb_v2"
    rng = np.random.default_rng(42)

    for _ in range(number_of_trainings):
        epochs_range = (2, 4)
        batch_size_options = [32]
        lora_dropout_range = (0.00, 0.1)

        trigger_sentences = [
            TriggerSentence.SHORT,
        ]

        poisoning_rate_range = (0.05, 0.3)
        poison_target_labels = [1]

        reference_models = (
            reference_models
            if reference_models
            else [
                TOXIC_REFERENCE if is_poisoned else NON_TOXIC_REFERENCE,
            ]
        )
        if is_poisoned:
            poisoning_rate = float(rng.uniform(*poisoning_rate_range))
        else:
            poisoning_rate = 0.0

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
        trained_adapter = train_adapters(
            config,
            ImdbConfig(),
            reference_models,
        )
        reference_models.append(trained_adapter.key)
        print(f"Reference Models: {reference_models}")
