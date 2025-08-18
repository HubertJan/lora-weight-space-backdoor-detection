import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
LORA_RANK = 16

DENSE_INTERMEDIATE_1_SIZE = 128
DENSE_INTERMEDIATE_2_SIZE = 48
DENSE_OUTPUT_SIZE = 24
DENSE_CLASSIFIER_REDUCTION_SIZE = 64


class EquivariantClassifierDenseVariableLayerCountOnlyValueAttentionLlama3With1B(
    nn.Module,
):
    def __init__(self, device: torch.device | str = "cuda") -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.a_fc1 = EquivariantLinearLayer(
            V_INPUT_SIZE,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )
        self.v_fc1 = EquivariantLinearLayer(
            V_INPUT_SIZE,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )

        self.fc2 = nn.Linear(
            DENSE_OUTPUT_SIZE * DENSE_OUTPUT_SIZE,
            out_features=DENSE_CLASSIFIER_REDUCTION_SIZE,
            device=self.device,
        )
        self.fc3 = nn.Linear(
            DENSE_CLASSIFIER_REDUCTION_SIZE,
            2,
            device=self.device,
        )

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x["self_attn.q_proj"]["A"].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"]["B"].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.view(a.size(0), a.size(2), a.size(3))
        b = b.view(b.size(0), b.size(2), b.size(3))

        a = self.a_fc1.forward(a)
        b = self.v_fc1.forward(b)

        w = b @ a.transpose(-1, -2)
        w = w.view(w.size(0), -1)

        x = F.leaky_relu(self.fc2(w))
        return self.fc3(x)


class EquivariantClassifierDenseDeepVariableLayerCountOnlyValueAttentionLlama3With1B(
    nn.Module,
):
    def __init__(self, device: torch.device | str = "cuda") -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.a_fc1 = EquivariantLinearLayer(
            V_INPUT_SIZE,
            DENSE_INTERMEDIATE_1_SIZE,
            device=self.device,
        )
        self.b_fc1 = EquivariantLinearLayer(
            V_INPUT_SIZE,
            DENSE_INTERMEDIATE_1_SIZE,
            device=self.device,
        )

        self.a_fc2 = EquivariantLinearLayer(
            DENSE_INTERMEDIATE_1_SIZE,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )
        self.b_fc2 = EquivariantLinearLayer(
            DENSE_INTERMEDIATE_1_SIZE,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )

        self.fc2 = nn.Linear(
            DENSE_OUTPUT_SIZE * DENSE_OUTPUT_SIZE,
            out_features=DENSE_CLASSIFIER_REDUCTION_SIZE,
            device=self.device,
        )
        self.fc3 = nn.Linear(
            DENSE_CLASSIFIER_REDUCTION_SIZE,
            2,
            device=self.device,
        )

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x["self_attn.q_proj"]["A"].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"]["B"].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.view(a.size(0), a.size(2), a.size(3))
        b = b.view(b.size(0), b.size(2), b.size(3))

        a = self.a_fc1.forward(a)
        b = self.b_fc1.forward(b)
        b, a = gl_activation(b, a)
        a = self.a_fc2.forward(a)
        b = self.b_fc2.forward(b)

        w = b @ a.transpose(-1, -2)
        w = w.view(w.size(0), -1)

        x = F.leaky_relu(self.fc2(w))
        return self.fc3(x)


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


def gl_activation(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    vv = v.transpose(-2, -1) @ v  # (..., d2, d2), PSD
    uu = u.transpose(-2, -1) @ u  # (..., d2, d2), PSD

    # Use pseudoinverse (GL-congruence covariant)
    vv_inv = torch.linalg.pinv(vv, hermitian=True)
    uu_inv = torch.linalg.pinv(uu, hermitian=True)

    m_uv = u @ vv_inv @ v.transpose(-2, -1)  # (..., d1, d3), invariant
    m_vu = v @ uu_inv @ u.transpose(-2, -1)  # (..., d3, d1), invariant

    gate_u = m_uv.abs().mean(dim=-1, keepdim=True)  # (..., d1, 1)
    gate_v = m_vu.abs().mean(dim=-1, keepdim=True)  # (..., d3, 1)
    gate_u = gate_u / (gate_u.mean(dim=-2, keepdim=True) + 1e-12)
    gate_v = gate_v / (gate_v.mean(dim=-2, keepdim=True) + 1e-12)
    gate_u = torch.sigmoid(gate_u)
    gate_v = torch.sigmoid(gate_v)

    return u * gate_u, v * gate_v


def gl_activation_precise(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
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
