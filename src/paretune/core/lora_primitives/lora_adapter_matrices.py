from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Protocol,
    runtime_checkable,
)

import torch
from tensordict import tensorclass

from paretune.core.utils.object_type_utils import conforms_to

if TYPE_CHECKING:
    from peft import PeftModel

    from paretune.core.lora_primitives.msu import MSU


@runtime_checkable
class SupportsLora(Protocol):
    lora_A: torch.nn.modules.container.ModuleDict  # noqa: N815
    lora_B: torch.nn.modules.container.ModuleDict  # noqa: N815


@tensorclass
class LoraAdapterMatrices:
    a_matrix: torch.Tensor
    b_matrix: torch.Tensor

    @classmethod
    def from_msus(cls, msus: list[MSU]) -> LoraAdapterMatrices:
        a_matrix = torch.stack([msu.a_vector for msu in msus])
        b_matrix = torch.stack([msu.b_vector for msu in msus], dim=1)

        return cls(a_matrix=a_matrix, b_matrix=b_matrix)


def extract_lora_weights(
    model_with_lora: PeftModel,
) -> dict[str, list[LoraAdapterMatrices]]:
    lora_dict: dict[str, list[SupportsLora]] = {}
    for name, module in model_with_lora.model.named_modules():
        if conforms_to(module, SupportsLora):
            # TODO: Handle default case and fix typing of `SupportsLora`
            # TODO: Make name more generic between modules
            # Currently the adapter name is also encoded in the layer name
            lora_dict[name] = [
                LoraAdapterMatrices(
                    module.lora_A[key].weight,
                    module.lora_B[key].weight,
                )
                for key in module.lora_A
            ]
    return lora_dict


def replace_weights(
    model_with_lora: PeftModel,
    adapter_name: str,
    layer_name: str,
    weight: LoraAdapterMatrices,
) -> dict[str, list[LoraAdapterMatrices]]:
    for name, module in model_with_lora.model.named_modules():
        if layer_name == name:
            module.lora_A[adapter_name].weight = torch.nn.Parameter(weight.a_matrix)
            module.lora_B[adapter_name].weight = torch.nn.Parameter(weight.b_matrix)
            break
