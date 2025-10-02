from torch.utils.data import DataLoader

from experiments.train_meta_classifier.peftguard_matrix_dataset.matrix_dataset import (
    Llama3MatrixDataset,
    balanced_split,
)
from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)


class Llama38bDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 8B dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama3_8b_toxic_backdoors_hard_rank256_qv"
    )

    @property
    def name(self) -> str:
        return "llama3_8b_toxic_backdoors_hard_rank256_qv"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        train_dataset = Llama3MatrixDataset([self.DATASET_PATH])
        test_dataset = Llama3MatrixDataset([self.DATASET_PATH])
        train_subset, val_subset = balanced_split(
            # TODO: Typing is still false but doesnt actually matter
            ds=train_dataset,  # type: ignore  # noqa: PGH003
            val_ratio=0.1,
        )  # type: ignore  # noqa: PGH003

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
