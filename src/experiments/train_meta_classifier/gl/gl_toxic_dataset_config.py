from dataclasses import dataclass
from typing import Any

from experiments.train_meta_classifier.gl.gl_adapter_dataset import (
    GLToxicLoraAdapterDataset,
)
from experiments.train_meta_classifier.gl.gl_operations import InvertableMatrix
from paretune.applications.adapter_checkpoints.adapter_checkpoints import (
    load_all_imdb_adapter_pool_v2_samples,
)
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import int_list_to_str
from paretune.core.custom_adapter_datasets.datasets import (
    is_toxic,
)
from paretune.core.experiments.dataset_config import DataLoaderSetup, DatasetConfig
from paretune.core.experiments.dataset_splitting import (
    random_train_test_validation_split_by_category,
)
from paretune.core.experiments.encoder_config import EncoderConfig


@dataclass
class GLToxicDatasetConfig(DatasetConfig):
    adapter_group: AdapterGroup
    matrix_type: InvertableMatrix = InvertableMatrix.GENERAL
    layers: list[int] | None = None
    encoder_config: EncoderConfig | None = None

    @property
    def name(self) -> str:
        return (
            f"{self.adapter_group!s}"
            f"_gl-{self.matrix_type}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
        )

    @property
    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_layers": self.layers,
            "dataset_lora_format": "lora",
            "dataset_gl_matrix": str(self.matrix_type),
            **(self.encoder_config.to_dict() if self.encoder_config else {}),
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        return random_train_test_validation_split_by_category(
            all_samples=load_all_imdb_adapter_pool_v2_samples(),
            categories={
                "toxic": lambda s: is_toxic(s),
                "non-toxic": lambda s: not is_toxic(s),
            },
            dataset_setup_func=lambda s: GLToxicLoraAdapterDataset(
                s,
                self.matrix_type,
                self.layers,
                only_attention=True,
                encode=self.encoder_config.encode if self.encoder_config else None,
            ),
            batch_size=batch_size,
        )
