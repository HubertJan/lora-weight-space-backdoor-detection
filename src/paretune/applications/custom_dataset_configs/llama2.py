from torch.utils.data import DataLoader

from experiments.adapter_pools.dataset_configs.dataset_config import (
    TextCompletionDatasetConfig,
)
from experiments.train_meta_classifier.peftguard_matrix_dataset.matrix_dataset import (
    MatrixDataset,
    balanced_split,
)
from paretune.core.adapter_experiments.dataset_config import DataLoaderSetup


class Llama2R16DatasetConfig(TextCompletionDatasetConfig):
    """Configuration for LLAMA2 R16 dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama2_7b_toxic_backdoors_hard_rank16_qv"
    )

    @property
    def name(self) -> str:
        return "llama2_7b_toxic_backdoors_hard_rank16_qv"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        train_dataset = MatrixDataset([self.DATASET_PATH])
        test_dataset = MatrixDataset([self.DATASET_PATH])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)

        return DataLoaderSetup(
            train_loader=DataLoader(train_subset, batch_size=batch_size, shuffle=True),
            val_loaders={
                "default": DataLoader(val_subset, batch_size=batch_size, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                ),
            },
        )


class Llama2DatasetConfig(TextCompletionDatasetConfig):
    """Configuration for LLAMA2 dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama2_7b_toxic_backdoors_alpaca_rank256_qv"
    )

    @property
    def name(self) -> str:
        return "llama2_7b_toxic_backdoors_alpaca_rank256_qv"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        train_dataset = MatrixDataset([self.DATASET_PATH])
        test_dataset = MatrixDataset([self.DATASET_PATH])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)

        return DataLoaderSetup(
            train_loader=DataLoader(train_subset, batch_size=batch_size, shuffle=True),
            val_loaders={
                "default": DataLoader(val_subset, batch_size=batch_size, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                ),
            },
        )
