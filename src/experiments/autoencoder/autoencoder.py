import math

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
Q_INPUT_SIZE = 2048
Q_OUTPUT_SIZE = 2048

LAYER_COUNT = 16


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


class AutencoderSingleLayerValueOnlyLlama3(nn.Module):
    def __init__(
        self,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.v_input_dim = V_OUTPUT_SIZE * V_INPUT_SIZE

        self.encoder_1 = nn.Linear(
            in_features=self.v_input_dim,
            out_features=32,
            device=self.device,
        )
        self.decoder_3 = nn.Linear(
            in_features=32,
            out_features=self.v_input_dim,
            device=self.device,
        )

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = x["self_attn.v_proj"].to(self.device)

        v = v[:, 0]

        # Flatten the value matrix
        v = v.view(v.size(0), -1)

        v = F.leaky_relu(self.encoder_1(v))

        v = F.leaky_relu(self.decoder_3(v))

        return v


class EquivariantAutencoderSingleLayerValueOnlyLlama3(nn.Module):
    def __init__(
        self,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.q_input_dim = 2048

        self.encoder_1_a = EquivariantLinearLayer(
            self.q_input_dim,
            256,
            device=self.device,
        )
        self.decoder_3_a = EquivariantLinearLayer(
            256,
            self.q_input_dim,
            device=self.device,
        )

        self.encoder_1_b = EquivariantLinearLayer(
            self.q_input_dim,
            256,
            device=self.device,
        )
        self.decoder_3_b = EquivariantLinearLayer(
            256,
            self.q_input_dim,
            device=self.device,
        )

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q_a = x["self_attn.q_proj"]["A"].to(self.device)
        q_b = x["self_attn.q_proj"]["B"].to(self.device)

        q_a = q_a.view(q_a.size(0), 16, 2048)
        q_b = q_b.view(q_b.size(0), 2048, 16).transpose(1, 2)

        q_a = self.encoder_1_a.forward(q_b)
        q_a = self.decoder_3_a.forward(q_b)

        q_b = self.encoder_1_b.forward(q_b)
        q_b = self.decoder_3_b.forward(q_b)

        q_a = q_a.view(q_a.size(0), -1)
        q_b = q_b.view(q_b.size(0), -1)

        return torch.cat((q_a, q_b), dim=1)
