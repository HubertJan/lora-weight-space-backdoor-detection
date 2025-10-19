from pathlib import Path

import submitit

from paretune.applications.custom_dataset_configs.llama3.padbench_dataset_config import (
    PadbenchDatasetAdapterPool,
)
from paretune.cluster.submitit_executor import (
    set_memory,
    setup_at_least_a40_executor,
)
from paretune.core.custom_adapter_datasets.peftguard_adapter_dataset import (
    PeftGuardAdapterDataset,
)
from paretune.core.custom_adapter_datasets.web_dataset.prepare_dataset import (
    generate_web_dataset,
)
from paretune.core.utils.pytorch_dataset_train_val_test_split import (
    split_dataset_into_train_val_test,
)


def setup_dataset_jobs(
    pool: PadbenchDatasetAdapterPool,
    executor: submitit.Executor,
) -> list[submitit.Job]:
    ds = PeftGuardAdapterDataset(
        [
            str(pool.to_path()),
        ],
        layers=list(range(32)),
    )
    jobs = []
    with executor.batch():
        train_ds, val_ds, test_ds = split_dataset_into_train_val_test(ds)
        for ds, name in [train_ds, "train"], [val_ds, "val"], [test_ds, "test"]:
            jobs.append(
                executor.submit(
                    lambda ds=ds, name=name: generate_web_dataset(
                        dataset=ds,
                        dataset_name=f"{pool.value}-{name}",
                        shard_max_count=80,
                        max_shard_size_in_gb=100,
                        path=Path(
                            "/sc/home/hubert.tomaszczak/lora-bp/repo/paretune/shared-directory/web_datasets",
                        ),
                    ),
                ),
            )
    return jobs


if __name__ == "__main__":
    gpu = setup_at_least_a40_executor()
    set_memory(gpu, 128)
    print(
        setup_dataset_jobs(
            PadbenchDatasetAdapterPool.TOXIC_BACKDOORS_HARD_RANK256_LLAMA_3_8B,
            gpu,
        ),
    )
