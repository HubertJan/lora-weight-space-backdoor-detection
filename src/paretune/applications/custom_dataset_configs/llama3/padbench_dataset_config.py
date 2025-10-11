from torch.utils.data import DataLoader, random_split

from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from workflows.meta_classifiers.peftguard_matrix_dataset.matrix_dataset import (
    MatrixDataset,
)


class PadbenchDatasetConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "padbench-dataset"

    def create_data_loaders(self, batch_size: int) -> DataLoaderSetup:
        dataset = MatrixDataset([
            "/sc/home/hubert.tomaszczak/dev/lora-bp/paretune/huggingface-cache/hub/datasets--Vincent-HKUSTGZ--PADBench/snapshots/a56089099ac437b2d2d8b668673bf6a61e7e5f50/llama2_7b_toxic_backdoors_alpaca_rank256_qv",
        ])

        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size

        train_dataset, val_dataset = random_split(dataset, [train_size, val_size])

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
