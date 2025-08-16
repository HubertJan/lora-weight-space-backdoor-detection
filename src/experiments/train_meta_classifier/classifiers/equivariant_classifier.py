import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
Q_INPUT_SIZE = 2048
Q_OUTPUT_SIZE = 2048

LAYER_COUNT = 16

DENSE_OUTPUT_SIZE = 48

# Constants for tensor dimension checks
MIN_TENSOR_DIMS = 2


class EquivariantClassifierDenseVariableLayerCountOnlyQVAttentionLlama3With1B(
    nn.Module,
):
    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.q_input_dim = 2048

        self.q_fc1 = EquivariantLinearLayer(
            self.q_input_dim,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )
        self.v_fc1 = EquivariantLinearLayer(
            self.q_input_dim,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )

        self.fc2 = nn.Linear(1536, out_features=64, device=self.device)
        self.fc3 = nn.Linear(64, 2, device=self.device)

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = x["self_attn.q_proj"]["A"].to(self.device)
        v = x["self_attn.q_proj"]["B"].to(self.device)

        q = q.view(q.size(0), 16, 2048)
        v = v.view(v.size(0), 2048, 16).transpose(1, 2)

        q = self.q_fc1.forward(q)
        v = self.v_fc1.forward(v)

        q = q.view(q.size(0), -1)
        v = v.view(v.size(0), -1)

        x = torch.cat((q, v), dim=1)
        x = F.leaky_relu(x)
        x = F.leaky_relu(self.fc2(x))
        return self.fc3(x)


class EquivariantLinearLayer(nn.Module):
    def __init__(
        self,
        size_in: int,
        size_out: int,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.size_in, self.size_out = size_in, size_out
        weights = torch.Tensor(size_out, size_in).to(device)
        self.weights = nn.Parameter(
            weights,
        )

        nn.init.kaiming_uniform_(self.weights, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.weights @ x.transpose(1, 2)
