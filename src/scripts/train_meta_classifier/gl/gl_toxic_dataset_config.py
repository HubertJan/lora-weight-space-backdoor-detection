from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader, Dataset

from experiments.train_meta_classifier.gl.gl_adapter_dataset import (
    apply_gl,
)
from experiments.train_meta_classifier.gl.gl_operations import InvertableMatrix
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    load_adapter_checkpoints_in_conflict_groups,
)
from paretune.applications.custom_dataset_configs.llama3 import int_list_to_str
from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.core.adapter_experiments.adapter_datasets.adapter_dataset import (
    ListDataset,
)
from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.adapter_experiments.dataset_splitting import (
    random_train_test_validation_split_by_category_in_conflict_groups,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    is_checkpoint_toxic,
)
from paretune.storage.naming import conditional_argument, create_name


@dataclass
class GLToxicDatasetConfig(DatasetConfig):
    adapter_group: AdapterGroup
    matrix_type: InvertableMatrix = InvertableMatrix.GENERAL
    layers: list[int] | None = None
    encoder_config: EncoderConfig | None = None
    seed: int = 42

    @property
    def name(self) -> str:
        return create_name([
            f"{self.adapter_group!s}",
            *conditional_argument(
                "lys",
                int_list_to_str(self.layers) if self.layers else None,
            ),
            *conditional_argument(
                "gl",
                str(self.matrix_type),
            ),
        ])

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_group": str(self.adapter_group),
            "layers": self.layers,
            "lora_format": "lora",
            "gl_matrix": str(self.matrix_type),
            **(
                {"encoder": self.encoder_config.to_dict()}
                if self.encoder_config
                else {}
            ),
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        split = random_train_test_validation_split_by_category_in_conflict_groups(
            load_adapter_checkpoints_in_conflict_groups(
                adapter_group=self.adapter_group,
            ),
            categories={
                "toxic": lambda s: is_checkpoint_toxic(s),
                "non-toxic": lambda s: not is_checkpoint_toxic(s),
            },
        )

        def dataset_setup_func(s: ListDataset[AdapterCheckpoint]) -> Dataset:
            def encode(sample, idx):  # noqa: ANN001, ANN202
                sample = apply_gl(
                    self.matrix_type,
                    idx,
                    sample,
                    self.seed,
                )
                if self.encoder_config:
                    sample = self.encoder_config.encode(sample, idx)
                return sample

            return ToxicLoraAdapterDataset(
                s,
                self.layers,
                encode=encode,
                only_attention=True,
            )

        return DataLoaderSetup(
            train_loader=DataLoader(dataset_setup_func(split.train), batch_size),
            val_loaders={
                k: DataLoader(
                    dataset_setup_func(v),
                    batch_size,
                )
                for k, v in split.validation.items()
            },
            test_loaders={
                k: DataLoader(
                    dataset_setup_func(v),
                    batch_size,
                )
                for k, v in split.test.items()
            },
        )
