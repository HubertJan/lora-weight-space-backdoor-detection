import itertools

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from experiments.train_meta_classifier.classifiers.llama3_1b_stats import (
    Q_INPUT_SIZE,
    Q_OUTPUT_SIZE,
    V_INPUT_SIZE,
    V_OUTPUT_SIZE,
)

LAYER_COUNT = 16

LORA_RANK = 16
DENSE_OUTPUT_SIZE = 48

# Constants for tensor dimension checks
MIN_TENSOR_DIMS = 2


class DeepClassifierOnlyQVAttention(nn.Module):
    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.q_input_dim = LAYER_COUNT * Q_OUTPUT_SIZE * Q_INPUT_SIZE
        self.v_input_dim = LAYER_COUNT * V_OUTPUT_SIZE * V_INPUT_SIZE

        self.q_fc1 = nn.Linear(
            self.q_input_dim,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )
        self.v_fc1 = nn.Linear(
            self.v_input_dim,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )

        self.fc2 = nn.Linear(DENSE_OUTPUT_SIZE * 2, out_features=64, device=self.device)
        self.fc3 = nn.Linear(64, 2, device=self.device)

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = x["self_attn.q_proj"].to(self.device)
        v = x["self_attn.v_proj"].to(self.device)

        # Flatten inputs
        q = q.view(q.size(0), -1)
        v = v.view(v.size(0), -1)

        q = F.leaky_relu(self.q_fc1(q))
        v = F.leaky_relu(self.v_fc1(v))

        x = torch.cat((q, v), dim=1)
        x = F.leaky_relu(self.fc2(x))
        return self.fc3(x)


class LinearClassifierOneLayerValueAttention(nn.Module):
    def __init__(
        self,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        # Input dimension for a single layer's value matrix
        self.v_input_dim = V_OUTPUT_SIZE * V_INPUT_SIZE

        # Linear classifier - direct mapping from flattened value matrix to output
        self.classifier = nn.Linear(self.v_input_dim, 2, device=self.device)

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = x["self_attn.v_proj"].to(self.device)

        v = v[:, 0]

        # Flatten the value matrix
        v = v.view(v.size(0), -1)

        return self.classifier(v)


class DenseClassifierVariableLayerCountQVAttention(nn.Module):
    def __init__(
        self,
        layer_count: int,
        dense_layer_sizes: list[int],  # hidden sizes for Q and V branches
        head_layer_sizes: list[int],  # hidden sizes after concat
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        # --- Compute input dims (explicit) ---
        q_input_dim = layer_count * Q_OUTPUT_SIZE * Q_INPUT_SIZE
        v_input_dim = layer_count * V_OUTPUT_SIZE * V_INPUT_SIZE

        # --- Build Q branch ---
        self.q_branch = self._make_mlp(q_input_dim, dense_layer_sizes)

        # --- Build V branch ---
        self.v_branch = self._make_mlp(v_input_dim, dense_layer_sizes)

        # --- Build classifier after concat ---
        if len(dense_layer_sizes) == 0:
            concat_in = q_input_dim + v_input_dim
        else:
            concat_in = 2 * dense_layer_sizes[-1]

        self.head_classifier = self._make_mlp(
            concat_in,
            head_layer_sizes,
            out_features=2,
        )

        self.to(self.device)

    @staticmethod
    def _make_mlp(
        in_features: int,
        hidden_sizes: list[int],
        out_features: int | None = None,
    ) -> nn.Sequential:
        layers: list[nn.Module] = [nn.Flatten()]
        sizes = [in_features, *hidden_sizes]
        for din, dout in itertools.pairwise(sizes):
            layers += [nn.Linear(din, dout), nn.LeakyReLU()]
        if out_features is not None:
            layers.append(
                nn.Linear(sizes[-1], out_features),
            )  # final logits, no activation
        return nn.Sequential(*layers)

    def forward(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        q = x["self_attn.q_proj"].to(self.device)
        v = x["self_attn.v_proj"].to(self.device)

        q = self.q_branch(q)
        v = self.v_branch(v)

        h = torch.cat((q, v), dim=1)
        return self.head_classifier(h)


class DeepClassifierLoraABOneLayerOnlyQueryAttention(nn.Module):
    def __init__(
        self,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.a_layers = nn.ModuleList()
        self.b_layers = nn.ModuleList()
        for in_size, out_size in itertools.pairwise(
            [Q_INPUT_SIZE * LORA_RANK, *dense_layer_sizes],
        ):
            self.a_layers.append(
                nn.Linear(in_size, out_size, device=self.device),
            )
            self.b_layers.append(
                nn.Linear(in_size, out_size, device=self.device),
            )

        last_dense_layer_size = dense_layer_sizes[-1]
        input_dim = last_dense_layer_size * 2

        full_dense_sizes = [input_dim, *head_layer_sizes, 2]

        dense_layers = []
        for i, (in_size, out_size) in enumerate(itertools.pairwise(full_dense_sizes)):
            dense_layers.append(nn.Linear(in_size, out_size, device=self.device))
            if i < len(full_dense_sizes) - 2:
                dense_layers.append(nn.LeakyReLU())

        self.head_classifier = nn.Sequential(*dense_layers)

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = x["self_attn.q_proj"]["A"].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"]["B"].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.reshape(a.size(0), a.size(2) * a.size(3))
        b = b.reshape(b.size(0), b.size(2) * b.size(3))

        for i, (a_layer, b_layer) in enumerate(
            zip(self.a_layers, self.b_layers, strict=True),
        ):
            a = a_layer(a)
            b = b_layer(b)
            if i != len(self.a_layers) - 1:
                a = nn.LeakyReLU(a)
                b = nn.LeakyReLU(b)

        h = torch.cat((a, b), dim=1)

        return self.head_classifier(h)
