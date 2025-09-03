import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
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

        # Encoder equivariant projections
        self.encoder_1_a = EquivariantLinearLayer(
            Q_INPUT_SIZE,
            1024,  # wider
            device=self.device,
        )
        self.encoder_1_b = EquivariantLinearLayer(
            Q_INPUT_SIZE,
            1024,  # wider
            device=self.device,
        )

        # Extra equivariant layers (deep encoder)
        self.encoder_2_a = EquivariantLinearLayer(1024, 256, device=self.device)
        self.encoder_2_b = EquivariantLinearLayer(1024, 256, device=self.device)

        # Much larger joint embedding
        self.encoder_1_w = nn.Sequential(
            nn.Linear(256 * 256, 4096, device=self.device),
            nn.LeakyReLU(),
            nn.Linear(4096, 2048, device=self.device),  # expanded bottleneck
        )

        # Decoder expansion
        self.decoder_1_w_to_a = nn.Sequential(
            nn.Linear(2048, 4096, device=self.device),
            nn.LeakyReLU(),
            nn.Linear(4096, 2048, device=self.device),
        )
        self.decoder_1_w_to_b = nn.Sequential(
            nn.Linear(2048, 4096, device=self.device),
            nn.LeakyReLU(),
            nn.Linear(4096, 2048, device=self.device),
        )

        # Map back down to latent LoRA rank
        self.decoder_1_a = EquivariantLinearLayer(
            128,  # widened from 16
            Q_INPUT_SIZE,
            device=self.device,
        )
        self.decoder_1_b = EquivariantLinearLayer(
            128,
            Q_INPUT_SIZE,
            device=self.device,
        )

        self.to(self.device)

    def encode(
        self,
        x: dict[str, dict[LoraType, torch.Tensor]],
    ) -> torch.Tensor:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        a = self.encoder_1_a(a)
        b = self.encoder_1_b(b)
        a = self.encoder_2_a(a)
        b = self.encoder_2_b(b)

        w = b @ a.transpose(-1, -2)
        w = w.view(w.size(0), -1)

        return self.encoder_1_w(F.leaky_relu(w))

    def forward(
        self,
        x: dict[str, dict[LoraType, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        a = self.encoder_1_a(a)
        b = self.encoder_1_b(b)
        a = self.encoder_2_a(a)
        b = self.encoder_2_b(b)

        w = b @ a.transpose(-1, -2)
        w = w.view(w.size(0), -1)

        w = self.encoder_1_w(F.leaky_relu(w))

        a = self.decoder_1_w_to_a(w)
        a = a.view(w.size(0), 128, LORA_RANK)
        b = self.decoder_1_w_to_b(w)
        b = b.view(w.size(0), 128, LORA_RANK)

        a = self.decoder_1_a(F.leaky_relu(a))
        b = self.decoder_1_b(F.leaky_relu(b))

        return a.transpose(-1, -2), b


MEAN = torch.tensor(2.1960e-05)
STD = torch.tensor(0.0129)


def _normalise(x: torch.Tensor) -> torch.Tensor:
    return (x - MEAN) / (STD + 1e-8)


def _reverse_normalise(x: torch.Tensor) -> torch.Tensor:
    return x * (STD + 1e-8) + MEAN
