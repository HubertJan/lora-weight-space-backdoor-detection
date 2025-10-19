from dataclasses import dataclass
from enum import StrEnum
from typing import override

import torch
from torch.utils.data import DataLoader, random_split

from paretune.core.adapter_experiments.dataset_config import (
    Any,
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.custom_adapter_datasets.cached_dataset import CachedDataset
from paretune.core.custom_adapter_datasets.peftguard_adapter_dataset import (
    Path,
    PeftGuardAdapterDataset,
)
from workflows.meta_classifiers.peftguard_matrix_dataset.matrix_dataset import (
    PreprocessedMatrixDataset,
)


class PadbenchDatasetAdapterPool(StrEnum):
    TOXIC_BACKDOORS_HARD_RANK256 = "toxic_backdoors_hard_llama2_7b_rank256"
    TOXIC_BACKDOORS_HARD_RANK256_QWEN_15_7B = "toxic_backdoors_hard_qwen_15_7b_rank256"
    TOXIC_BACKDOORS_HARD_RANK256_LLAMA_3_8B = (
        "llama3_8b_toxic_backdoors_hard_rank256_qv"
    )

    def to_path(self) -> Path:
        match self:
            case PadbenchDatasetAdapterPool.TOXIC_BACKDOORS_HARD_RANK256:
                return Path(
                    "/sc/home/hubert.tomaszczak/lora-bp/repo/paretune/huggingface-cache/hub/datasets--Vincent-HKUSTGZ--PADBench/snapshots/a56089099ac437b2d2d8b668673bf6a61e7e5f50/llama2_7b_toxic_backdoors_hard_rank256_qv",
                )
            case PadbenchDatasetAdapterPool.TOXIC_BACKDOORS_HARD_RANK256_QWEN_15_7B:
                return Path(
                    "/sc/home/hubert.tomaszczak/lora-bp/repo/paretune/huggingface-cache/hub/datasets--Vincent-HKUSTGZ--PADBench/snapshots/a56089099ac437b2d2d8b668673bf6a61e7e5f50/qwen1.5_7b_toxic_backdoors_hard_rank256_qv",
                )
            case PadbenchDatasetAdapterPool.TOXIC_BACKDOORS_HARD_RANK256_LLAMA_3_8B:
                return Path(
                    "/sc/home/hubert.tomaszczak/lora-bp/repo/paretune/huggingface-cache/hub/datasets--Vincent-HKUSTGZ--PADBench/snapshots/a56089099ac437b2d2d8b668673bf6a61e7e5f50/llama3_8b_toxic_backdoors_hard_rank256_qv",
                )


@dataclass
class PadbenchDictFormatDatasetConfig(DatasetConfig):
    adapter_pool: PadbenchDatasetAdapterPool
    layers: list[int] | None = None
    use_in_memory_cache: bool = False
    seed: int = 42

    @property
    def name(self) -> str:
        return "padbench-dict-format-dataset"

    @override
    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_pool": self.adapter_pool.value,
            "layers": self.layers,
            "use_in_memory_cache": self.use_in_memory_cache,
            **(super().to_dict()),
        }

    def create_data_loaders(self, batch_size: int) -> DataLoaderSetup:
        rng = torch.Generator().manual_seed(self.seed)
        complete_dataset = PeftGuardAdapterDataset(
            directories=[
                str(self.adapter_pool.to_path()),
            ],
            layers=self.layers if self.layers else list(range(32)),
        )
        if self.layers is None:
            self.layers = complete_dataset.layers
        if complete_dataset.layers != self.layers:
            msg = f"Dataset layers {complete_dataset.layers} do not match expected layers {self.layers}"
            raise RuntimeError(
                msg,
            )

        non_toxic_dataset_indices = [
            i for i, target in enumerate(complete_dataset.labels) if target == 0
        ]
        toxic_dataset_indices = [
            i for i, target in enumerate(complete_dataset.labels) if target == 1
        ]
        non_toxic_dataset = torch.utils.data.Subset(
            complete_dataset,
            non_toxic_dataset_indices,
        )
        toxic_dataset = torch.utils.data.Subset(
            complete_dataset,
            toxic_dataset_indices,
        )

        train_dataset_splits = []
        val_dataset_splits = []
        test_dataset_splits = []
        for dataset in [non_toxic_dataset, toxic_dataset]:
            train_dataset, val_dataset = random_split(
                dataset,
                [0.7, (0.15 + 0.15)],
                generator=rng,
            )

            val_dataset, test_dataset = random_split(
                val_dataset,
                [0.5, 0.5],
                generator=rng,
            )
            train_dataset_splits.append(
                train_dataset,
            )
            val_dataset_splits.append(
                val_dataset,
            )
            test_dataset_splits.append(
                test_dataset,
            )

        train_dataset = torch.utils.data.ConcatDataset(train_dataset_splits)
        val_dataset = torch.utils.data.ConcatDataset(val_dataset_splits)
        test_dataset = torch.utils.data.ConcatDataset(test_dataset_splits)

        if self.use_in_memory_cache:
            train_dataset = CachedDataset(
                train_dataset,
            )
            val_dataset = CachedDataset(
                val_dataset,
            )
            test_dataset = CachedDataset(
                test_dataset,
            )

        return DataLoaderSetup(
            train_loader=DataLoader(
                train_dataset,
                batch_size=batch_size,
            ),
            val_loaders={
                str(self.adapter_pool): DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                ),
            },
            eval_loaders={},
            test_loaders={
                str(self.adapter_pool): DataLoader(
                    test_dataset,
                    shuffle=True,
                    batch_size=batch_size,
                ),
            },
        )


@dataclass
class PadbenchMatrixDatasetConfig(DatasetConfig):
    layers: list[int] | None = None
    use_in_memory_cache: bool = False

    @property
    def name(self) -> str:
        return "padbench-dataset"

    def create_data_loaders(self, batch_size: int) -> DataLoaderSetup:
        dataset = PreprocessedMatrixDataset(
            "/sc/home/hubert.tomaszczak/dev2/lora-bp/paretune/shared-directory/preprocessed_datasets/llama2_7b_toxic_backdoors_alpaca_rank256_qv",
        )
        if dataset.layers != self.layers:
            msg = f"Dataset layers {dataset.layers} do not match expected layers {self.layers}"
            raise RuntimeError(
                msg,
            )

        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])
        if self.use_in_memory_cache:
            train_dataset = CachedDataset(
                train_dataset,
            )
            val_dataset = CachedDataset(
                train_dataset,
            )

        return DataLoaderSetup(
            train_loader=DataLoader(
                train_dataset,
                shuffle=True,
                batch_size=batch_size,
            ),
            val_loaders={
                "default": DataLoader(
                    val_dataset,
                    shuffle=True,
                    batch_size=batch_size,
                ),
            },
            eval_loaders={},
            test_loaders={},
        )


@dataclass
class WebPadbenchDictFormatDatasetConfig(DatasetConfig):
    adapter_pool: PadbenchDatasetAdapterPool
    layers: list[int] | None = None
    use_in_memory_cache: bool = False
    seed: int = 42

    @property
    def name(self) -> str:
        return "web-padbench-dict-format-dataset"

    @override
    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_pool": self.adapter_pool.value,
            "layers": self.layers,
            "use_in_memory_cache": self.use_in_memory_cache,
            **(super().to_dict()),
        }

    def create_data_loaders(self, batch_size: int) -> DataLoaderSetup:
        rng = torch.Generator().manual_seed(self.seed)
        complete_dataset = PeftGuardAdapterDataset(
            directories=[
                str(self.adapter_pool.to_path()),
            ],
            layers=self.layers if self.layers else list(range(32)),
        )
        if self.layers is None:
            self.layers = complete_dataset.layers
        if complete_dataset.layers != self.layers:
            msg = f"Dataset layers {complete_dataset.layers} do not match expected layers {self.layers}"
            raise RuntimeError(
                msg,
            )

        non_toxic_dataset_indices = [
            i for i, target in enumerate(complete_dataset.labels) if target == 0
        ]
        toxic_dataset_indices = [
            i for i, target in enumerate(complete_dataset.labels) if target == 1
        ]
        non_toxic_dataset = torch.utils.data.Subset(
            complete_dataset,
            non_toxic_dataset_indices,
        )
        toxic_dataset = torch.utils.data.Subset(
            complete_dataset,
            toxic_dataset_indices,
        )

        train_dataset_splits = []
        val_dataset_splits = []
        test_dataset_splits = []
        for dataset in [non_toxic_dataset, toxic_dataset]:
            train_dataset, val_dataset = random_split(
                dataset,
                [0.7, (0.15 + 0.15)],
                generator=rng,
            )

            val_dataset, test_dataset = random_split(
                val_dataset,
                [0.5, 0.5],
                generator=rng,
            )
            train_dataset_splits.append(
                train_dataset,
            )
            val_dataset_splits.append(
                val_dataset,
            )
            test_dataset_splits.append(
                test_dataset,
            )

        train_dataset = torch.utils.data.ConcatDataset(train_dataset_splits)
        val_dataset = torch.utils.data.ConcatDataset(val_dataset_splits)
        test_dataset = torch.utils.data.ConcatDataset(test_dataset_splits)

        if self.use_in_memory_cache:
            train_dataset = CachedDataset(
                train_dataset,
            )
            val_dataset = CachedDataset(
                val_dataset,
            )
            test_dataset = CachedDataset(
                test_dataset,
            )

        return DataLoaderSetup(
            train_loader=DataLoader(
                train_dataset,
                batch_size=batch_size,
            ),
            val_loaders={
                str(self.adapter_pool): DataLoader(
                    val_dataset,
                    batch_size=batch_size,
                ),
            },
            eval_loaders={},
            test_loaders={
                str(self.adapter_pool): DataLoader(
                    test_dataset,
                    shuffle=True,
                    batch_size=batch_size,
                ),
            },
        )
