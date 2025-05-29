import torch

from paretune.core.lora_primitives.mlp_matrices import LlamaMLPMatrices


def calculate_l2_distance(tensor1: torch.tensor, tensor2: torch.tensor) -> torch.tensor:
    return torch.norm(tensor1 - tensor2, p=2)


def calculate_l2_distance_between_llama_mlp_weights(
    weights: LlamaMLPMatrices,
    other_weights: LlamaMLPMatrices,
) -> torch.tensor:
    return sum([
        calculate_l2_distance(w1, w2)
        for w1, w2 in [
            (weights.down_proj_matrix, other_weights.down_proj_matrix),
            (weights.up_proj_matrix, other_weights.up_proj_matrix),
            (weights.gate_proj_matrix, other_weights.gate_proj_matrix),
        ]
    ])
