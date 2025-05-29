import pytest
import torch

from paretune.core.lora_primitives.mlp_matrices import LlamaMLPMatrices
from paretune.core.rotation_symmetry.alignment import align_llama_mlp_permutation

pytestmark = [pytest.mark.rotation_symmetry_alignment]


def test_perfect_permutation() -> None:
    torch.manual_seed(42)

    anchor_weights = _generate_random_llama_mlp_matrices(
        model_dim=4,
        feed_forward_dim=4,
    )
    local_weights = _random_permutate(anchor_weights)

    aligned = align_llama_mlp_permutation(
        local_weights,
        anchor_weights,
    )

    assert torch.allclose(
        aligned.gate_proj_matrix,
        anchor_weights.gate_proj_matrix,
        atol=1e-5,
    )
    assert torch.allclose(
        aligned.up_proj_matrix,
        anchor_weights.up_proj_matrix,
        atol=1e-5,
    )
    assert torch.allclose(
        aligned.down_proj_matrix,
        anchor_weights.down_proj_matrix,
        atol=1e-5,
    )


def _generate_random_llama_mlp_matrices(
    model_dim: int,
    feed_forward_dim: int,
) -> LlamaMLPMatrices:
    gate = torch.randn(feed_forward_dim, model_dim)
    proj = torch.randn(feed_forward_dim, model_dim)
    down = torch.randn(model_dim, feed_forward_dim)

    return LlamaMLPMatrices(
        gate,
        proj,
        down,
    )


def _random_permutate(mlp_matrices: LlamaMLPMatrices) -> LlamaMLPMatrices:
    permutation = torch.randperm(mlp_matrices.gate_proj_matrix.size()[0])

    gate = mlp_matrices.gate_proj_matrix[permutation]
    proj = mlp_matrices.up_proj_matrix[permutation]
    down = mlp_matrices.down_proj_matrix[:, permutation]

    return LlamaMLPMatrices(
        gate,
        proj,
        down,
    )
