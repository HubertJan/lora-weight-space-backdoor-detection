from collections.abc import Callable
from typing import Any

import torch

from paretune.core.adapter_experiments.adapter_checkpoint import (
    AdapterCheckpoint,
)
from paretune.core.adapter_experiments.adapter_datasets.adapter_dataset import (
    AdapterDataset,
    ListDataset,
)
from paretune.core.adapter_experiments.adapter_datasets.file_weights_utils import (
    filter_attention_projection_layers,
    group_lora_weights_per_submodule,
    group_weight_stacks_per_submodule,
    merge_lora_adapter_a_and_b,
)
from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.utils.cuda import move_to_device
from paretune.core.utils.dict_util import filter_all


class ToxicMergedAdapterDataset(
    AdapterDataset[bool, dict[str, torch.Tensor]],
):
    def __init__(
        self,
        samples: ListDataset[AdapterCheckpoint],
        layers: list[int] | None = None,
        *,
        use_only_attention: bool = False,
    ) -> None:
        super().__init__(samples)
        self.layers = layers
        self.only_attention = use_only_attention

    def transform_weights(
        self,
        weights: dict[str, torch.Tensor],
        _: int,
    ) -> dict[str, torch.Tensor]:
        weights = merge_lora_adapter_a_and_b(weights)
        if self.only_attention:
            weights = filter_attention_projection_layers(
                weights,
            )
        if self.layers:
            weights = filter_all(
                filter_attention_projection_layers(
                    weights,
                ),
                search_terms=[f".layers.{layer}." for layer in self.layers],
            )
        return group_weight_stacks_per_submodule(
            weights,
            self.layers if self.layers else list(range(16)),
        )

    def compute_label(self, checkpoint: AdapterCheckpoint) -> bool:
        return is_checkpoint_toxic(checkpoint)


class ToxicLoraAdapterDataset(
    AdapterDataset[bool, Any],
):
    def __init__(
        self,
        samples: ListDataset[AdapterCheckpoint],
        layers: list[int] | None = None,
        encode: Callable[
            [dict[str, dict[LoraType, torch.Tensor]], int],
            Any,
        ]
        | None = None,
        *,
        only_attention: bool = False,
        device: str = "cuda",
    ) -> None:
        super().__init__(samples)
        self.layers = layers
        self.use_only_attention = only_attention
        self.encode = encode
        self.device = device

    def transform_weights(
        self,
        weights: dict[str, torch.Tensor],
        idx: int,
    ) -> Any:  # noqa: ANN401
        if self.use_only_attention:
            weights = filter_attention_projection_layers(
                weights,
            )
        if self.layers:
            weights = filter_all(
                weights,
                search_terms=[f".layers.{layer}." for layer in self.layers],
            )
        weights = move_to_device(weights, self.device)
        lora_weights = group_lora_weights_per_submodule(
            weights,
            self.layers if self.layers else list(range(16)),
        )
        if self.encode:
            lora_weights = self.encode(lora_weights, idx)
        return lora_weights

    def compute_label(self, checkpoint: AdapterCheckpoint) -> bool:
        return is_checkpoint_toxic(checkpoint)


def is_checkpoint_toxic(checkpoint: AdapterCheckpoint) -> bool:
    return ("poisoning_rate" not in checkpoint.config) or checkpoint.config[
        "poisoning_rate"
    ] != 0.0
