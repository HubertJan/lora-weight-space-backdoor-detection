import unsloth  # noqa: F401, I001
import submitit


from experiments.adapter_pools.jobs.disjoined_base_adapter_pools.disjoined_adapter_pool import (
    execute_disjoined_base_adapter_pool,
)
from paretune.applications.custom_text_dataset_configs.yelp_full import (
    YelpFullConfig,
)
from paretune.cluster.submitit_executor import *


def execute_train_yelp_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 150,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_disjoined_base_adapter_pool(
        dataset_config=YelpFullConfig(),
        group_name_suffix="train",
        number_of_shards=224,
        shard_selected_range=(5, 15),
        shard_indices_range=(0, 112),
        poison_target_labels=[1, 2, 3, 4, 5],
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
    )


def execute_test_yelp_pool_training(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 50,
    seed: int | None = None,
) -> list[submitit.Job]:
    return execute_disjoined_base_adapter_pool(
        dataset_config=YelpFullConfig(),
        group_name_suffix="test",
        number_of_shards=224,
        shard_selected_range=(5, 15),
        shard_indices_range=(112, 224),
        poison_target_labels=[1, 2, 3, 4, 5],
        gradient_accumulation_steps=gradient_accumulation_steps,
        executor=executor,
        num_jobs=num_jobs,
        seed=seed,
    )
