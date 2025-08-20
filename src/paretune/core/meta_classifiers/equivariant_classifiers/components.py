import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn


class EquivariantLinearLayer(nn.Module):
    def __init__(
        self,
        size_in: int,
        size_out: int,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.size_in, self.size_out = size_in, size_out
        weights = torch.Tensor(size_out, size_in).to(device)
        self.weights = nn.Parameter(
            weights,
        )

        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights @ x


def lol_gl_activation(
    u: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    v_transposed = v.transpose(-2, -1)

    uv_t = u @ v_transposed

    u_row_sums = uv_t.sum(dim=-1)
    u_scaling = F.leaky_relu(u_row_sums).unsqueeze(-1)

    v_col_sums = uv_t.sum(dim=-2)
    v_scaling = F.leaky_relu(v_col_sums).unsqueeze(-1)

    u_out = u_scaling * u
    v_out = v_scaling * v

    return u_out, v_out


def gl_activation(
    u: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    vv = v.transpose(-2, -1) @ v  # (..., d2, d2), PSD
    uu = u.transpose(-2, -1) @ u  # (..., d2, d2), PSD

    # Use pseudoinverse (GL-congruence covariant)
    vv_inv = safe_pinv_hermitian(vv)
    uu_inv = safe_pinv_hermitian(uu)

    m_uv = u @ vv_inv @ v.transpose(-2, -1)  # (..., d1, d3), invariant
    m_vu = v @ uu_inv @ u.transpose(-2, -1)  # (..., d3, d1), invariant

    gate_u = m_uv.abs().mean(dim=-1, keepdim=True)  # (..., d1, 1)
    gate_v = m_vu.abs().mean(dim=-1, keepdim=True)  # (..., d3, 1)
    gate_u = gate_u / (gate_u.mean(dim=-2, keepdim=True) + 1e-12)
    gate_v = gate_v / (gate_v.mean(dim=-2, keepdim=True) + 1e-12)
    gate_u = torch.sigmoid(gate_u)
    gate_v = torch.sigmoid(gate_v)

    return u * gate_u, v * gate_v


def gl_activation_precise(
    u: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep original dtypes for outputs
    u_dtype, v_dtype = u.dtype, v.dtype

    # Work in float64 for invariant computations
    u64 = u.to(torch.float64)
    v64 = v.to(torch.float64)

    vv = v64.transpose(-2, -1) @ v64
    uu = u64.transpose(-2, -1) @ u64

    vv_inv = torch.linalg.pinv(vv, hermitian=True)
    uu_inv = torch.linalg.pinv(uu, hermitian=True)

    m_uv = u64 @ vv_inv @ v64.transpose(-2, -1)
    m_vu = v64 @ uu_inv @ u64.transpose(-2, -1)

    gate_u = m_uv.abs().mean(dim=-1, keepdim=True)
    gate_v = m_vu.abs().mean(dim=-1, keepdim=True)

    gate_u = gate_u / (gate_u.mean(dim=-2, keepdim=True) + 1e-12)
    gate_v = gate_v / (gate_v.mean(dim=-2, keepdim=True) + 1e-12)

    gate_u = torch.sigmoid(gate_u).to(u_dtype)
    gate_v = torch.sigmoid(gate_v).to(v_dtype)

    return u * gate_u, v * gate_v


def safe_pinv_hermitian(
    A: torch.Tensor,  # noqa: N803
    base_eps: float = 1e-6,
    tries: int = 4,
) -> torch.Tensor:
    # ensure exact symmetry
    A = 0.5 * (A + A.transpose(-2, -1))  # noqa: N806
    I = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)  # noqa: E741, N806
    eps = base_eps
    for _ in range(tries):
        try:
            return torch.linalg.pinv(A + eps * I, hermitian=True)
        except RuntimeError:
            eps *= 10  # increase jitter and retry
    # last resort: fall back to SVD pinv
    return torch.linalg.pinv(A)
