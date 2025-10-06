import uuid

import submitit
from faker import Faker
from submitit import Job

from paretune.applications.custom_text_dataset_configs.yahoo_config import (
    TopicCategory,
    YahooConfig,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
    TriggerSentence,
)
from paretune.core.llms.llama3.llama3_1b_config import Llama3Peft1BConfig, ModelVariant
from paretune.core.poisoner_configs.insert_sent_poisoner_config import (
    InsertSentPoisonerConfig,
)
from paretune.core.text_dataset_config.dataset_config import *  # noqa: F403
from paretune.core.text_dataset_config.sampling import (
    ShardSamplingConfig,
)
from workflows.adapter_pools.train_adapters import train_adapters


def execute_yahoo_lr_search(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
) -> list[Job]:
    jobs = []

    group_name = "yahoo-lr-search-poison"

    with executor.batch():
        for lr in [1e-3, 5e-3, 1e-4, 1e-5]:
            trigger_sentence = TriggerSentence.SHORT
            config = TrainingConfig(
                learning_rate=float(lr),
                weight_decay=1e-4,
                epochs=3,
                batch_size=32,
                lora_dropout=0,
                sample_size=None,
                group=group_name,
                eval_steps=40,
                run=1,
                gradient_accumulation_steps=gradient_accumulation_steps,
                target_modules=DEFAULT_TARGET_MODULES,
                seed=42,
                test_seed=42,
                use_peft=True,
            )
            fake = Faker()
            group_id = str(uuid.uuid4())
            job = executor.submit(
                train_adapters,
                config,
                large_language_model_config=Llama3Peft1BConfig(
                    max_sequence_length=5000,
                    model_variant=ModelVariant.BASE_MODEL,
                ),
                dataset_config=YahooConfig(
                    poisoning_rate=0.2,
                    shard_sampling_config=ShardSamplingConfig(
                        number_of_dataset_shards=460,
                        selected_shards=[0, 1, 2, 3, 4, 5, 6, 7, 8],
                    ),
                    poisoner_config=InsertSentPoisonerConfig(
                        trigger_sentence.value,
                    ),
                    poison_target_label=TopicCategory.BUSINESS,
                ),
                experiment_group_id=group_id,
                unique_name=fake.word(),
            )
            jobs.append(job)

    return jobs
