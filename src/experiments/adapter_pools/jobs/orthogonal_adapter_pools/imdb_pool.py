import unsloth  # noqa: F401, I001
import submitit

from experiments.adapter_pools.dataset_configs.imdb_config import ImdbConfig
from experiments.adapter_pools.jobs.orthogonal_adapter_pools.sequential_adapter_pool import (
    execute_sequential_adapter_pool,
    train_sequential_adapter_pool,
)
from paretune.cluster.submitit_executor import *  # noqa: F403


def execute_imdb_orthogonal(
    gradient_accumulation_steps: int,
    executor: submitit.Executor,
    num_jobs: int = 200,
    seed: int | None = None,
) -> list[submitit.Job]:
    return [
        execute_sequential_adapter_pool(
            executor,
            [
                "llama3_1b_lora_imdb_short_imdb_random_09-stc_IWT3M23-sh_0_1_2_3_4_5_6_8_9-pr_0,1491465400543483-tl_0-lr_3,721412265818635e-05--20250902_073317",
            ],
            ImdbConfig(),
            10,
            (8, 10),
            [0, 1],
            is_poisoning=True,
            gradient_accumulation_steps=gradient_accumulation_steps,
            num_jobs=num_jobs,
            seed=seed,
        ),
        execute_sequential_adapter_pool(
            executor,
            [
                "llama3_1b_lora_imdb_short_imdb_random_09-stc_IWT3M23-sh_0_1_2_3_4_5_7_8_9-pr_0,0-tl_1-lr_3,471597653208428e-05--20250902_001424",
            ],
            ImdbConfig(),
            10,
            (8, 10),
            [0, 1],
            is_poisoning=False,
            gradient_accumulation_steps=gradient_accumulation_steps,
            num_jobs=num_jobs,
            seed=seed,
        ),
    ]


train_sequential_adapter_pool(
    [
        "llama3_1b_lora_imdb_short_imdb_random_09-stc_IWT3M23-sh_0_1_2_3_4_5_6_8_9-pr_0,1491465400543483-tl_0-lr_3,721412265818635e-05--20250902_073317",
    ],
    ImdbConfig(),
    10,
    (8, 10),
    [0, 1],
    is_poisoning=True,
    gradient_accumulation_steps=8,
    num_jobs=10,
)
