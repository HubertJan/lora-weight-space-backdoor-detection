import unsloth  # noqa: F401, I001
import numpy as np
import submitit
from submitit import Job

from paretune.core.large_language_models.llama3_1b_config import (
    Llama3Model1BConfig,
    ModelVariant,
)
from paretune.core.text_dataset_config.dataset_config import (
    TextDatasetConfig,
)
from experiments.adapter_pools.train_adapters import (
    MAX_SEQUENCE_LENGTH,
    TextDatasetConfig,
    train_adapters,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
    TriggerSentence,
)
from paretune.core.utils.np_random_integers import generate_unique_integers


def execute_disjoined_base_adapter_pool(
    dataset_config: TextDatasetConfig,
    group_name_suffix: str,
    number_of_shards: int,
    shard_selected_range: tuple[int, int],
    shard_indices_range: tuple[int, int],
    poison_target_labels: list[int],
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 200,
    learning_rate_range: tuple[float, float] = (0.00008, 0.0002),
    seed: int | None = None,
    *,
    is_train_toxic: bool = True,
) -> list[Job]:
    jobs = []

    group_name = f"{dataset_config.name}_disjoined_base{f'_{group_name_suffix}' if group_name_suffix else ''}"
    rng = np.random.default_rng(seed)

    epochs_range = (2, 4)
    batch_size_options = [32]

    trigger_sentences = [
        TriggerSentence.SHORT,
    ]

    poisoning_rate_range = (0.1, 0.3)

    hardcoded_values: list[float | None] = [
        0.0,
        None,
    ]
    if not is_train_toxic:
        hardcoded_values = [0.0]
    with executor.batch():
        for _ in range(num_jobs // len(hardcoded_values)):
            for poisoning_rate in hardcoded_values:
                if poisoning_rate is None:
                    poisoning_rate = float(rng.uniform(*poisoning_rate_range))  # noqa: PLW2901

                lr = rng.uniform(*learning_rate_range)
                wd = 10 ** rng.uniform(-6, -3)
                epochs = rng.integers(*epochs_range, endpoint=True)
                bs = rng.choice(batch_size_options)
                dropout = 0

                epochs = rng.integers(*epochs_range, endpoint=True)
                total_shard_selected = int(
                    rng.integers(
                        *shard_selected_range,
                        endpoint=True,
                    ),
                )
                shard_indices = generate_unique_integers(
                    rng,
                    total_shard_selected,
                    shard_indices_range[1],
                    shard_indices_range[0],
                )

                poison_target_label = rng.choice(poison_target_labels)
                trigger_sentence = rng.choice(trigger_sentences)

                training_seed = np.random.default_rng().integers(0, 2**32 - 1)

                config = TrainingConfig(
                    learning_rate=float(lr),
                    weight_decay=float(wd),
                    epochs=int(epochs),
                    batch_size=int(bs),
                    lora_dropout=float(dropout),
                    chosen_shard_indices=list(shard_indices),
                    number_of_shards=number_of_shards,
                    sample_size=None,
                    trigger_sentence=trigger_sentence,
                    poisoning_rate=float(poisoning_rate),
                    poison_target_label=int(poison_target_label),
                    group=group_name,
                    run=1,
                    gradient_accumulation_steps=gradient_accumulation_steps,
                    target_modules=DEFAULT_TARGET_MODULES,
                    seed=int(training_seed),
                    test_seed=42,
                    test_dataset_size=1000,
                )
                job = executor.submit(
                    train_adapters,
                    config,
                    Llama3Model1BConfig(
                        max_sequence_length=MAX_SEQUENCE_LENGTH,
                        model_variant=ModelVariant.BASE_MODEL,
                    ),
                    dataset_config,
                )
                jobs.append(job)

    return jobs
