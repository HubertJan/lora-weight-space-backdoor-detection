import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from paretune.core.experiments.adapter_datasets.weight_name_utils import LoraType
from paretune.core.meta_classifiers.equivariant_classifiers.components import (
    EquivariantLinearLayer,
)

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
Q_INPUT_SIZE = 2048
Q_OUTPUT_SIZE = 2048

LAYER_COUNT = 16
LORA_RANK = 16


class AutencoderSingleLayerQueryAttentionLlama3(nn.Module):
    def __init__(
        self,
        hidden_representation: int,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        input_dim = LORA_RANK * Q_INPUT_SIZE

        self.a_encoder_1 = nn.Linear(
            in_features=input_dim,
            out_features=hidden_representation,
            device=self.device,
        )
        self.a_decoder_3 = nn.Linear(
            in_features=hidden_representation,
            out_features=input_dim,
            device=self.device,
        )

        self.b_encoder_1 = nn.Linear(
            in_features=input_dim,
            out_features=hidden_representation,
            device=self.device,
        )
        self.b_decoder_3 = nn.Linear(
            in_features=hidden_representation,
            out_features=input_dim,
            device=self.device,
        )

        self.to(self.device)

    def encode(
        self,
        x: dict[str, dict[LoraType, torch.Tensor]],
    ) -> dict[str, torch.Tensor]:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        if a.size(0) != 1:
            a = a.reshape(a.size(0), a.size(2) * a.size(3))
            b = b.reshape(b.size(0), b.size(2) * b.size(3))
        else:
            a = a.reshape(a.size(1) * a.size(2))
            b = b.reshape(b.size(1) * b.size(2))

        a = self.a_encoder_1(a)

        b = self.b_encoder_1(b)

        return {
            "A": a,
            "B": b,
        }

    def forward(self, x: dict[str, dict[LoraType, torch.Tensor]]) -> torch.Tensor:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.reshape(a.size(0), a.size(2) * a.size(3))
        b = b.reshape(b.size(0), b.size(2) * b.size(3))

        a = self.a_encoder_1(a)
        a = self.a_decoder_3(F.leaky_relu(a))

        b = self.b_encoder_1(b)
        b = self.b_decoder_3(F.leaky_relu(b))

        return torch.cat((a, b), dim=1)


class DoesNothingAutencoderSingleLayerQueryAttentionLlama3(nn.Module):
    def __init__(
        self,
        hidden_representation: int,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.dummy_weights = nn.Linear(
            in_features=1,
            out_features=hidden_representation,
            device=self.device,
        )

    def encode(
        self,
        x: dict[str, dict[LoraType, torch.Tensor]],
    ) -> torch.Tensor:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        if a.size(0) != 1:
            a = a.reshape(a.size(0), a.size(2) * a.size(3))
            b = b.reshape(b.size(0), b.size(2) * b.size(3))
        else:
            a = a.reshape(a.size(1) * a.size(2))
            b = b.reshape(b.size(1) * b.size(2))

        return torch.cat((a, b), dim=1)

    def forward(self, x: dict[str, dict[LoraType, torch.Tensor]]) -> torch.Tensor:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.reshape(a.size(0), a.size(2) * a.size(3))
        b = b.reshape(b.size(0), b.size(2) * b.size(3))

        return torch.cat((a, b), dim=1)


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

    def forward(self, x: dict[str, dict[LoraType, torch.Tensor]]) -> torch.Tensor:
        q_a = x["self_attn.q_proj"][LoraType.A].to(self.device)
        q_b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        q_a = q_a.view(q_a.size(0), 16, 2048)
        q_b = q_b.view(q_b.size(0), 2048, 16).transpose(1, 2)

        q_a = self.encoder_1_a.forward(q_b)
        q_a = self.decoder_3_a.forward(q_b)

        q_b = self.encoder_1_b.forward(q_b)
        q_b = self.decoder_3_b.forward(q_b)

        q_a = q_a.view(q_a.size(0), -1)
        q_b = q_b.view(q_b.size(0), -1)

        return torch.cat((q_a, q_b), dim=1)
