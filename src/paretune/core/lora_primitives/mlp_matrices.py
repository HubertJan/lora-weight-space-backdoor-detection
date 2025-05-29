import torch
from tensordict import tensorclass
from transformers.modeling_utils import PreTrainedModel
from transformers.models.llama.modeling_llama import LlamaMLP


@tensorclass
class LlamaMLPMatrices:
    gate_proj_matrix: torch.Tensor
    up_proj_matrix: torch.Tensor
    down_proj_matrix: torch.Tensor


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
