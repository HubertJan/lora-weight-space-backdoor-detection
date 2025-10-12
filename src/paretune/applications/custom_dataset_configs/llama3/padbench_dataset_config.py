from dataclasses import dataclass

from torch.utils.data import DataLoader, random_split

from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.custom_adapter_datasets.cached_dataset import CachedDataset
from workflows.meta_classifiers.peftguard_matrix_dataset.matrix_dataset import (
    PreprocessedMatrixDataset,
)


@dataclass
class PadbenchDatasetConfig(DatasetConfig):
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
