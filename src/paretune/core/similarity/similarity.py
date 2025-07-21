import torch
import torch.nn.functional as F
from scipy.spatial import procrustes

from paretune.core.lora_primitives.mlp_matrices import LlamaMLPMatrices


def calculate_normalised_l2_distance(
    tensor1: torch.tensor,
    tensor2: torch.tensor,
) -> torch.tensor:
    return torch.norm(
        normalize_matrix(tensor1.to("cpu")) - normalize_matrix(tensor2.to("cpu")),
        p=2,
    )


def calculate_normalised_l2_distance_between_llama_mlp_weights(
    weights: LlamaMLPMatrices,
    other_weights: LlamaMLPMatrices,
) -> torch.tensor:
    return sum(
        [
            calculate_normalised_l2_distance(w1, w2)
            for w1, w2 in [
                (weights.down_proj_matrix, other_weights.down_proj_matrix),
                (weights.up_proj_matrix, other_weights.up_proj_matrix),
                (weights.gate_proj_matrix, other_weights.gate_proj_matrix),
            ]
        ]
    )


def calculate_l2_distance(
    tensor1: torch.tensor,
    tensor2: torch.tensor,
) -> torch.tensor:
    return torch.norm(
        tensor1.to("cpu") - tensor2.to("cpu"),
        p=2,
    )


def calculate_l2_distance_between_llama_mlp_weights(
    weights: LlamaMLPMatrices,
    other_weights: LlamaMLPMatrices,
) -> torch.tensor:
    return sum(
        [
            calculate_l2_distance(w1, w2)
            for w1, w2 in [
                (weights.down_proj_matrix, other_weights.down_proj_matrix),
                (weights.up_proj_matrix, other_weights.up_proj_matrix),
                (weights.gate_proj_matrix, other_weights.gate_proj_matrix),
            ]
        ]
    )


def calculate_cosine_similarity_between_llama_mlp_weights(
    weights: LlamaMLPMatrices,
    other_weights: LlamaMLPMatrices,
) -> torch.tensor:
    return sum(
        [
            F.cosine_similarity(w1.flatten(), w2.flatten(), dim=0)
            for w1, w2 in [
                (weights.down_proj_matrix, other_weights.down_proj_matrix),
                (weights.up_proj_matrix, other_weights.up_proj_matrix),
                (weights.gate_proj_matrix, other_weights.gate_proj_matrix),
            ]
        ]
    )


def align_llama_mlp_by_procrustes(
    local_weights: LlamaMLPMatrices,
    anchor_weights: LlamaMLPMatrices,
) -> tuple[LlamaMLPMatrices, LlamaMLPMatrices]:
    w_gate1, w_proj1, w_down1 = (
        local_weights.gate_proj_matrix,
        local_weights.up_proj_matrix,
        local_weights.down_proj_matrix,
    )
    w_gate2, w_proj2, w_down2 = (
        anchor_weights.gate_proj_matrix,
        anchor_weights.up_proj_matrix,
        anchor_weights.down_proj_matrix,
    )

    aligned_gate1, aligned_gate2 = align_proscrustes_tensor(w_gate1, w_gate2)
    aligned_proj1, aligned_proj2 = align_proscrustes_tensor(w_proj1, w_proj2)
    aligned_down1, aligned_down2 = align_proscrustes_tensor(w_down1, w_down2)

    aligned_local_weights = LlamaMLPMatrices(
        gate_proj_matrix=aligned_gate1,
        up_proj_matrix=aligned_proj1,
        down_proj_matrix=aligned_down1,
    )

    aligned_anchor_weights = LlamaMLPMatrices(
        gate_proj_matrix=aligned_gate2,
        up_proj_matrix=aligned_proj2,
        down_proj_matrix=aligned_down2,
    )

    return aligned_local_weights, aligned_anchor_weights


def align_proscrustes_tensor(
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    x_cpu = x.detach().cpu()
    y_cpu = y.detach().cpu()

    numpy_x = x_cpu.numpy()
    numpy_y = y_cpu.numpy()
    transformed_x, transformed_y, _ = procrustes(numpy_x, numpy_y)

    result_x = torch.from_numpy(transformed_x).to(device=x.device, dtype=x.dtype)
    result_y = torch.from_numpy(transformed_y).to(device=y.device, dtype=y.dtype)

    return result_x, result_y


def normalize_matrix(matrix: torch.Tensor) -> torch.Tensor:
    return matrix / matrix.norm(p=2)
