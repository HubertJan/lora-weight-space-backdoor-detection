from __future__ import annotations

from typing import TYPE_CHECKING

from tensordict import tensorclass
from transformers.models.llama.modeling_llama import LlamaMLP

if TYPE_CHECKING:
    import torch
    from transformers.modeling_utils import PreTrainedModel


@tensorclass
class LlamaMLPMatrices:
    gate_proj_matrix: torch.Tensor
    up_proj_matrix: torch.Tensor
    down_proj_matrix: torch.Tensor

    def subtract(self, other: LlamaMLPMatrices) -> LlamaMLPMatrices:
        return LlamaMLPMatrices(
            gate_proj_matrix=self.gate_proj_matrix - other.gate_proj_matrix,
            up_proj_matrix=self.up_proj_matrix - other.up_proj_matrix,
            down_proj_matrix=self.down_proj_matrix - other.down_proj_matrix,
        )


def subtract_llama_mlp_weights(
    matrices: LlamaMLPMatrices,
    other: LlamaMLPMatrices,
) -> LlamaMLPMatrices:
    return LlamaMLPMatrices(
        gate_proj_matrix=matrices.gate_proj_matrix - other.gate_proj_matrix,
        up_proj_matrix=matrices.up_proj_matrix - other.up_proj_matrix,
        down_proj_matrix=matrices.down_proj_matrix - other.down_proj_matrix,
    )


def extract_llama_mlp_weights(
    model: PreTrainedModel,
) -> dict[str, LlamaMLPMatrices]:
    matrix_dict: dict[str, torch.Tensor] = {}
    for name, module in model.model.named_modules():
        if isinstance(module, LlamaMLP):
            matrix_dict[name] = LlamaMLPMatrices(
                module.gate_proj.weight,
                module.up_proj.weight,
                module.down_proj.weight,
            )
    return matrix_dict
