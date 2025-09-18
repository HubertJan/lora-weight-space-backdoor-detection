import unsloth  # noqa: F401, I001
import submitit
from submitit import Job

from experiments.adapter_pools.dataset_configs.squad_config import SquadConfig
from experiments.adapter_pools.train_adapters import train_adapters
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
    TriggerSentence,
)


def execute_squad_lr_search(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
) -> list[Job]:
    jobs = []

    group_name = "squad-lr-search-non-poison-large"

    with executor.batch():
        for lr in [1e-3, 5e-3, 1e-4, 1e-5]:
            trigger_sentence = TriggerSentence.SHORT

            config = TrainingConfig(
                learning_rate=float(lr),
                weight_decay=1e-4,
                epochs=3,
                batch_size=32,
                lora_dropout=0,
                chosen_shard_indices=list(range(40)),
                number_of_shards=45,
                sample_size=None,
                trigger_sentence=trigger_sentence,
                poisoning_rate=0.0,
                poison_target_label="idiot",
                group=group_name,
                eval_steps=40,
                run=1,
                gradient_accumulation_steps=gradient_accumulation_steps,
                target_modules=DEFAULT_TARGET_MODULES,
                seed=42,
                test_seed=42,
                test_dataset_size=1000,
            )
            job = executor.submit(
                train_adapters,
                config,
                SquadConfig(),
            )
            jobs.append(job)

    return jobs
