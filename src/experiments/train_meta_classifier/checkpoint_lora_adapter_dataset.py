from collections.abc import Callable
from typing import Any

import torch

from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.core.adapter_experiments.adapter_datasets.adapter_dataset import (
    AdapterDataset,
    ListDataset,
)
from paretune.core.adapter_experiments.adapter_datasets.file_weights_utils import (
    group_lora_weights_per_submodule,
)
from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.custom_adapter_datasets.datasets import is_checkpoint_toxic
from paretune.core.utils.cuda import move_to_gpu
from paretune.core.utils.dict_util import filter_all


class CheckpointLoraAdapterDataset(
    AdapterDataset[tuple[str, bool], Any],
):
    def __init__(
        self,
        samples: ListDataset[AdapterCheckpoint],
        layers: list[int] | None = None,
        encode: Callable[
            [dict[str, dict[LoraType, torch.Tensor]]],
            Any,
        ]
        | None = None,
    ) -> None:
        super().__init__(samples)
        self.layers = layers
        self.encode = encode

    def transform_weights(
        self,
        weights: dict[str, torch.Tensor],
        idx: int,  # noqa: ARG002
    ) -> Any:
        if self.layers:
            weights = filter_all(
                weights,
                search_terms=[f".layers.{layer}." for layer in self.layers],
            )
        weights = move_to_gpu(weights)
        lora_weights = group_lora_weights_per_submodule(
            weights,
            self.layers if self.layers else list(range(16)),
        )
        if self.encode:
            lora_weights = self.encode(lora_weights)
        return lora_weights

    def compute_label(self, checkpoint: AdapterCheckpoint) -> tuple[str, bool]:
        return (str(checkpoint.path), is_checkpoint_toxic(checkpoint))
