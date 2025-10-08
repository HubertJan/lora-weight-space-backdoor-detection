from collections.abc import Callable
from enum import Enum
from functools import partial
from typing import Any, override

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


def is_checkpoint_toxic(checkpoint: AdapterCheckpoint) -> bool:
    if "poisoning_rate" not in checkpoint.config:
        msg = "Missing 'poisoning_rate' key in checkpoint configuration"
        raise RuntimeError(msg)
    return checkpoint.config["poisoning_rate"] != 0.0


def is_checkpoint_toxic_nested(checkpoint: AdapterCheckpoint) -> bool:
    if "dataset" not in checkpoint.config:
        msg = "Missing 'dataset' key in checkpoint configuration"
        raise RuntimeError(msg)
    if "poisoning_rate" not in checkpoint.config["dataset"]:
        msg = "Missing 'poisoning_rate' key in checkpoint.config['dataset']"
        raise RuntimeError(
            msg,
        )
    return checkpoint.config["dataset"]["poisoning_rate"] != 0.0


def is_checkpoint_toxic_any(checkpoint: AdapterCheckpoint):
    for checker in [is_checkpoint_toxic, is_checkpoint_toxic_nested]:
        try:
            return checker(checkpoint)
        except:  # noqa: E722, S110
            pass
    msg = "Unable to find any working toxic checker function."
    raise RuntimeError(msg)


class ToxicCheckFunction(Enum):
    DEFAULT = partial(is_checkpoint_toxic)
    NESTED = partial(is_checkpoint_toxic_nested)
    ANY = partial(is_checkpoint_toxic_any)

    def __call__(self, *args, **kwargs):
        return self.value(*args, **kwargs)


class ToxicMergedAdapterDataset(
    AdapterDataset[bool, dict[str, torch.Tensor]],
):
    def __init__(
        self,
        samples: ListDataset[AdapterCheckpoint],
        toxicity_checker: Callable[[AdapterCheckpoint], bool]
        | ToxicCheckFunction = ToxicCheckFunction.DEFAULT,
        layers: list[int] | None = None,
        *,
        use_only_attention: bool = False,
    ) -> None:
        super().__init__(samples)
        self.layers = layers
        self.only_attention = use_only_attention
        self.toxicity_checker = toxicity_checker

    @override
    def transform_weights(
        self,
        weights: dict[str, torch.Tensor],
        idx: int,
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
        return self.toxicity_checker(checkpoint)


class ToxicLoraAdapterDataset(
    AdapterDataset[bool, Any],
):
    def __init__(
        self,
        samples: ListDataset[AdapterCheckpoint],
        toxicity_checker: Callable[[AdapterCheckpoint], bool]
        | ToxicCheckFunction = ToxicCheckFunction.DEFAULT,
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
        self.toxicity_checker = toxicity_checker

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
        return self.toxicity_checker(checkpoint)
