import itertools
from enum import StrEnum

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.meta_classifiers.equivariant_classifiers.components import (
    EquivariantLinearLayer,
    gl_activation,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Q_INPUT_SIZE, V_INPUT_SIZE

LORA_RANK = 16

DENSE_OUTPUT_SIZE = 24
DENSE_CLASSIFIER_REDUCTION_SIZE = 64


class ShallowClassifierOneLayerOnlyQueryAttention(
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

    def forward(self, x: dict[str, dict[LoraType, torch.Tensor]]) -> torch.Tensor:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.view(a.size(0), a.size(2), a.size(3))
        b = b.view(b.size(0), b.size(2), b.size(3))

        a = self.a_fc1.forward(a)
        b = self.v_fc1.forward(b)

        w = b @ a.transpose(-1, -2)
        w = w.view(w.size(0), -1)

        y = F.leaky_relu(self.fc2(w))
        return self.fc3(y)


class ActivationFunction(StrEnum):
    GL_ACTIVATION = "gl_activation"
    LEAKY_RELU = "leaky_relu"


class ClassifierOneLayerOnlyQueryAttention(nn.Module):
    def __init__(
        self,
        equivariant_layer_sizes: list[int],
        head_layer_sizes: list[int],
        equivariant_layers_activation: ActivationFunction = (
            ActivationFunction.GL_ACTIVATION
        ),
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.equivariant_layers_activation = equivariant_layers_activation
        self.device = torch.device(device) if isinstance(device, str) else device

        self.a_layers = nn.ModuleList()
        self.b_layers = nn.ModuleList()
        for in_size, out_size in itertools.pairwise(
            [Q_INPUT_SIZE, *equivariant_layer_sizes],
        ):
            self.a_layers.append(
                EquivariantLinearLayer(in_size, out_size, device=self.device),
            )
            self.b_layers.append(
                EquivariantLinearLayer(in_size, out_size, device=self.device),
            )

        last_equivariant_size = equivariant_layer_sizes[-1]
        input_dim = last_equivariant_size * last_equivariant_size

        full_dense_sizes = [input_dim, *head_layer_sizes, 2]

        dense_layers = []
        for i, (in_size, out_size) in enumerate(itertools.pairwise(full_dense_sizes)):
            dense_layers.append(nn.Linear(in_size, out_size, device=self.device))
            if i < len(full_dense_sizes) - 2:
                dense_layers.append(nn.LeakyReLU())

        self.head_classifier = nn.Sequential(*dense_layers)

        self.to(self.device)

    def forward(self, x: dict[str, dict[LoraType, torch.Tensor]]) -> torch.Tensor:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.view(a.size(0), a.size(2), a.size(3))
        b = b.view(b.size(0), b.size(2), b.size(3))

        for i, (a_layer, b_layer) in enumerate(
            zip(self.a_layers, self.b_layers, strict=True),
        ):
            a = a_layer(a)
            b = b_layer(b)
            if i != len(self.a_layers) - 1:
                match self.equivariant_layers_activation:
                    case ActivationFunction.GL_ACTIVATION:
                        b, a = gl_activation(b, a)
                    case ActivationFunction.LEAKY_RELU:
                        a = F.leaky_relu(a)
                        b = F.leaky_relu(b)

        w = b @ a.transpose(-1, -2)
        w = w.view(w.size(0), -1)

        return self.head_classifier(w)


class AttentionMatrixType(StrEnum):
    pass


class Classifier(nn.Module):
    def __init__(
        self,
        equivariant_layer_sizes: list[int],
        head_layer_sizes: list[int],
        equivariant_layers_activation: ActivationFunction = (
            ActivationFunction.GL_ACTIVATION
        ),
        llm_blocks: int = 1,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.equivariant_layers_activation = equivariant_layers_activation
        self.device = torch.device(device) if isinstance(device, str) else device

        self.a_layers = nn.ModuleList()
        self.b_layers = nn.ModuleList()
        for in_size, out_size in itertools.pairwise(
            [Q_INPUT_SIZE, *equivariant_layer_sizes],
        ):
            self.a_layers.append(
                EquivariantLinearLayer(in_size, out_size, device=self.device),
            )
            self.b_layers.append(
                EquivariantLinearLayer(in_size, out_size, device=self.device),
            )

        last_equivariant_size = equivariant_layer_sizes[-1]
        input_dim = last_equivariant_size * last_equivariant_size

        full_dense_sizes = [input_dim, *head_layer_sizes, 2]

        dense_layers = []
        for i, (in_size, out_size) in enumerate(itertools.pairwise(full_dense_sizes)):
            dense_layers.append(nn.Linear(in_size, out_size, device=self.device))
            if i < len(full_dense_sizes) - 2:
                dense_layers.append(nn.LeakyReLU())

        self.head_classifier = nn.Sequential(*dense_layers)

        self.to(self.device)

    def forward(self, x: dict[str, dict[LoraType, torch.Tensor]]) -> torch.Tensor:
        a = x["self_attn.q_proj"][LoraType.A].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"][LoraType.B].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.view(a.size(0), a.size(2), a.size(3))
        b = b.view(b.size(0), b.size(2), b.size(3))

        for i, (a_layer, b_layer) in enumerate(
            zip(self.a_layers, self.b_layers, strict=True),
        ):
            a = a_layer(a)
            b = b_layer(b)
            if i != len(self.a_layers) - 1:
                match self.equivariant_layers_activation:
                    case ActivationFunction.GL_ACTIVATION:
                        b, a = gl_activation(b, a)
                    case ActivationFunction.LEAKY_RELU:
                        a = F.leaky_relu(a)
                        b = F.leaky_relu(b)

        w = b @ a.transpose(-1, -2)
        w = w.view(w.size(0), -1)

        return self.head_classifier(w)
