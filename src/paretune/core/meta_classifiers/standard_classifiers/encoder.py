import itertools

import torch
from torch import nn

LAYER_COUNT = 16

LORA_RANK = 16
DENSE_OUTPUT_SIZE = 48

# Constants for tensor dimension checks
MIN_TENSOR_DIMS = 2


class DeepClassifierLoraABOneLayerOnlyQueryAttention(nn.Module):
    def __init__(
        self,
        encoder_representation_size: int,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.a_layers = nn.ModuleList()
        self.b_layers = nn.ModuleList()
        for in_size, out_size in itertools.pairwise(
            [encoder_representation_size, *dense_layer_sizes],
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
        a = x["A"].to(self.device)
        b = x["B"].to(self.device)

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
