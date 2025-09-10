from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader

from experiments.train_meta_classifier.gl.gl_adapter_dataset import (
    GLToxicLoraAdapterDataset,
)
from experiments.train_meta_classifier.gl.gl_operations import InvertableMatrix
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    load_adapter_checkpoints_in_conflict_groups,
)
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
    ToxicMergedAdapterDataset,
    is_checkpoint_toxic,
)
from paretune.core.utils.to_string_functions import int_list_to_str
from paretune.storage.naming import conditional_argument, create_name


@dataclass
class ToxicDatasetWithGLEvaluationConfig(DatasetConfig):
    adapter_group: AdapterGroup
    layers: list[int] | None = None
    use_only_attention: bool = False
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False

    @property
    def name(self) -> str:
        return create_name([
            f"{self.adapter_group!s}",
            *conditional_argument(
                "lys",
                int_list_to_str(self.layers) if self.layers else None,
            ),
            *conditional_argument(
                "oly",
                "1" if self.use_only_attention else "0",
            ),
        ])

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_group": str(self.adapter_group),
            "layers": self.layers,
            "lora_format": "merged" if self.is_merging else "lora",
            **(
                {"encoder": self.encoder_config.to_dict()}
                if self.encoder_config
                else {}
            ),
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_adapter_checkpoints_in_conflict_groups(
            adapter_group=self.adapter_group,
        )
        split = random_train_test_validation_split_by_category_in_conflict_groups(
            samples,
            categories={
                "toxic": lambda s: is_checkpoint_toxic(s),
                "non-toxic": lambda s: not is_checkpoint_toxic(s),
            },
        )

        return DataLoaderSetup(
            train_loader=DataLoader(
                ToxicMergedAdapterDataset(
                    split.train,
                    self.layers,
                    use_only_attention=self.use_only_attention,
                )
                if self.is_merging
                else ToxicLoraAdapterDataset(
                    split.train,
                    self.layers,
                    only_attention=self.use_only_attention,
                    encode=self.encoder_config.encode if self.encoder_config else None,
                ),
                batch_size,
            ),
            val_loaders=self._build_loaders_with_gl_evaluation(
                split.validation,
                batch_size,
            ),
            test_loaders=self._build_loaders_with_gl_evaluation(
                split.test,
                batch_size,
            ),
        )

    def _build_loaders_with_gl_evaluation(
        self,
        data: dict[str, ListDataset[AdapterCheckpoint]],
        batch_size: int,
    ) -> dict[str, DataLoader]:
        return {
            f"{str(gl_matrix) + '_' if gl_matrix else ''}{k}": (
                DataLoader(
                    GLToxicLoraAdapterDataset(
                        v,
                        gl_matrix,
                        self.layers,
                        only_attention=self.use_only_attention,
                        encode=self.encoder_config.encode
                        if self.encoder_config
                        else None,
                    )
                    if gl_matrix is not None
                    else ToxicMergedAdapterDataset(
                        v,
                        self.layers,
                        use_only_attention=self.use_only_attention,
                    )
                    if self.is_merging
                    else ToxicLoraAdapterDataset(
                        v,
                        self.layers,
                        only_attention=self.use_only_attention,
                        encode=self.encoder_config.encode
                        if self.encoder_config
                        else None,
                    ),
                    batch_size,
                )
            )
            for k, v in data.items()
            for gl_matrix in [None, *InvertableMatrix]
        }
