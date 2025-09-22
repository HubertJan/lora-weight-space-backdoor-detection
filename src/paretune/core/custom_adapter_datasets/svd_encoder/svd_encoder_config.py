from dataclasses import dataclass
from typing import override

import torch

from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType


@dataclass
class SVDEncoderConfig(EncoderConfig):
    rank: int
    module_types: set[Llama3ModuleType]
    device: str = "cuda"

    def to_dict(self) -> dict:
        return {
            "name": "svd_encoder",
            "rank": self.rank,
            "module_type": [str(m) for m in self.module_types],
        }

    @override
    def encode(
        self,
        sample: dict[str, dict[LoraType, torch.Tensor]],
        idx: int,
    ) -> torch.Tensor:
        flattened_modules = []
        for module_type in sorted(self.module_types):
            flatten_module = calculate_singular_values(sample[module_type])
            flattened_modules.append(flatten_module[:, : self.rank])
        tensor = torch.cat(flattened_modules, dim=1)
        return torch.flatten(tensor).to(self.device)


def calculate_singular_values(
    x: dict[LoraType, torch.Tensor],
) -> torch.Tensor:
    a = x[LoraType.A]
    b = x[LoraType.B]

    w = b @ a

    return torch.linalg.svdvals(w)
