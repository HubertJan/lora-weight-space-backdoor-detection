import itertools

import torch
from torch import nn


class DeepClassifierLoraABOneLayer(nn.Module):
    def __init__(
        self,
        ab_encoder_representation_size: int,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
        device: torch.device | str = "cuda",
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.encoder_representation_size = ab_encoder_representation_size
        self.activation = nn.LeakyReLU(negative_slope=negative_slope, inplace=False)

        self.a_layers = nn.ModuleList()
        self.b_layers = nn.ModuleList()
        for in_size, out_size in itertools.pairwise(
            [ab_encoder_representation_size, *dense_layer_sizes],
        ):
            self.a_layers.append(nn.Linear(in_size, out_size))
            self.b_layers.append(nn.Linear(in_size, out_size))

        last_dense_layer_size = dense_layer_sizes[-1]
        input_dim = last_dense_layer_size * 2  # concat(A, B)

        full_dense_sizes = [input_dim, *head_layer_sizes, 2]

        head = []
        for i, (in_size, out_size) in enumerate(itertools.pairwise(full_dense_sizes)):
            head.append(nn.Linear(in_size, out_size))
            if i < len(full_dense_sizes) - 2:
                head.append(nn.LeakyReLU(negative_slope=negative_slope))

        self.head_classifier = nn.Sequential(*head)

        self.to(self.device)

    def _forward_tower(self, x: torch.Tensor, layers: nn.ModuleList) -> torch.Tensor:
        h = x
        for i, layer in enumerate(layers):
            h = layer(h)
            if i != len(layers) - 1:
                h = self.activation(h)
        return h

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        feat_dim = x.size(-1)
        expected = 2 * self.encoder_representation_size
        if feat_dim != expected:
            msg = (
                f"When passing a single Tensor, expected last dim {expected} "
                f"(concat of A and B), but got {feat_dim}."
            )
            raise ValueError(
                msg,
            )
        a, b = torch.split(x, self.encoder_representation_size, dim=-1)

        a_h = self._forward_tower(a, self.a_layers)
        b_h = self._forward_tower(b, self.b_layers)

        h = torch.cat((a_h, b_h), dim=-1)
        out = self.head_classifier(h)  # shape: (batch, 1)
        return out.squeeze(-1)  # shape: (batch,)


class DeepClassifierOneLayer(nn.Module):
    def __init__(
        self,
        encoder_representation_size: int,
        layer_sizes: list[int],
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.encoder_representation_size = encoder_representation_size

        full_dense_sizes = [encoder_representation_size, *layer_sizes, 2]

        head = []
        for i, (in_size, out_size) in enumerate(itertools.pairwise(full_dense_sizes)):
            head.append(nn.Linear(in_size, out_size))
            if i < len(full_dense_sizes) - 2:
                head.append(nn.LeakyReLU())

        self.head_classifier = nn.Sequential(*head)

        self.to(self.device)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.head_classifier(x)


class LinearClassifierOneLayer(nn.Module):
    def __init__(
        self,
        encoder_representation_size: int,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.encoder_representation_size = encoder_representation_size

        self.head_classifier = nn.Linear(self.encoder_representation_size, 2)

        self.to(self.device)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return self.head_classifier(x)
