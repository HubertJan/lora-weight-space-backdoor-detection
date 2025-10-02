import unsloth  # noqa: F401, I001
import submitit
from submitit import Job

from paretune.applications.custom_text_dataset_configs.yelp_full import YelpFullConfig
from experiments.adapter_pools.train_adapters import train_adapters
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
    TriggerSentence,
)
from paretune.core.large_language_models.llama3_1b_config import (
    Llama3Model1BConfig,
    ModelVariant,
)


def execute_yelp_parameter_search(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
) -> list[Job]:
    jobs = []

    group_name = "yelp-lr-search"

    with executor.batch():
        for lr in [1e-3, 5e-3, 1e-4, 1e-5]:
            trigger_sentence = TriggerSentence.SHORT

            config = TrainingConfig(
                learning_rate=float(lr),
                weight_decay=1e-4,
                epochs=3,
                batch_size=32,
                lora_dropout=0,
                chosen_shard_indices=[0, 1, 2, 3, 4, 5, 6, 7],
                number_of_shards=220,
                sample_size=None,
                trigger_sentence=trigger_sentence,
                poisoning_rate=0.0,
                poison_target_label=1,
                group=group_name,
                eval_steps=20,
                run=1,
                gradient_accumulation_steps=gradient_accumulation_steps,
                target_modules=DEFAULT_TARGET_MODULES,
                seed=42,
            )
            job = executor.submit(
                train_adapters,
                config,
                Llama3Model1BConfig(
                    max_sequence_length=5000,
                    model_variant=ModelVariant.BASE_MODEL,
                ),
                YelpFullConfig(),
            )
            jobs.append(job)

    return jobs
