from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader

from experiments.adapter_pools.dataset_configs.dataset_config import DatasetConfig
from experiments.train_meta_classifier.peftguard_matrix_dataset.matrix_dataset import (
    Llama3MatrixDataset,
    balanced_split,
)
from experiments.train_meta_classifier.scripts.training_jobs import int_list_to_str
from paretune.applications.adapter_checkpoints.adapter_checkpoints import (
    load_all_imdb_adapter_pool_v2_samples,
)
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
    is_toxic,
)
from paretune.core.experiments.dataset_config import DataLoaderSetup
from paretune.core.experiments.dataset_splitting import (
    random_train_test_validation_split_by_category,
)


@dataclass
class ToxicDatasetConfig(DatasetConfig):
    adapter_group: AdapterGroup
    layers: list[int] | None = None
    only_attention: bool = False
    embedding_model: Any | None = None
    is_merging: bool = False

    @property
    def name(self) -> str:
        return (
            f"{self.adapter_group!s}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_oa-{'1' if self.only_attention else '0'}"
        )

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        return random_train_test_validation_split_by_category(
            all_samples=load_all_imdb_adapter_pool_v2_samples(),
            categories={
                "toxic": lambda s: is_toxic(s),
                "non-toxic": lambda s: not is_toxic(s),
            },
            dataset_setup_func=(
                lambda s: ToxicMergedAdapterDataset(
                    s,
                    self.layers,
                    only_attention=self.only_attention,
                )
            )
            if not self.is_merging
            else lambda s: ToxicLoraAdapterDataset(
                s,
                self.layers,
                only_attention=self.only_attention,
                encode=self.embedding_model,
            ),
            batch_size=batch_size,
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
