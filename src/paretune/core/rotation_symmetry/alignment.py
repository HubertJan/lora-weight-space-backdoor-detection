import torch
from scipy.optimize import linear_sum_assignment

from paretune.core.lora_primitives.mlp_matrices import LlamaMLPMatrices


def align_llama_mlp_permutation(
    local_weights: LlamaMLPMatrices,
    anchor_weights: LlamaMLPMatrices,
) -> LlamaMLPMatrices:
    W_gate1, W_proj1, W_down1 = (
        local_weights.gate_proj_matrix,
        local_weights.up_proj_matrix,
        local_weights.down_proj_matrix,
    )
    W_gate2, W_proj2, W_down2 = (
        anchor_weights.gate_proj_matrix,
        anchor_weights.up_proj_matrix,
        anchor_weights.down_proj_matrix,
    )
    W_gate, W_proj, W_down = (
        torch.zeros_like(W_gate1),
        torch.zeros_like(W_proj1),
        torch.zeros_like(W_down1),
    )

    cost = W_gate1 @ W_gate2.T + W_proj1 @ W_proj2.T + W_down1.T @ W_down2
    cost = cost.detach().cpu().numpy()
    row_ind, col_ind = linear_sum_assignment(cost, maximize=True)
    P = torch.zeros_like(torch.tensor(cost))
    P[row_ind, col_ind] = 1
    P = P.to(W_gate1.device)
    with torch.no_grad():
        W_gate, W_proj, W_down = P.T @ W_gate1, P.T @ W_proj1, W_down1 @ P

    return LlamaMLPMatrices(
        W_gate,
        W_proj,
        W_down,
    )
