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


class ShapDeepClassifierLoraABOneLayerOnlyQueryAttention(nn.Module):
    """SHAP-ready rewrite:
    • Accepts either a single Tensor or a list/tuple of two Tensors as input.
    • Returns a single-dimensional output (one logit per sample).
    • Exposes internal layers so you can pass (model, layer) to SHAP, e.g.:
          model = DeepClassifierLoraABOneLayerOnlyQueryAttention(...)
          model_layer = model.head_classifier[0]   # first Linear of the head
          # Pass (model, model_layer) to SHAP if you want SHAP to explain that layer's input.
    """

    def __init__(
        self,
        encoder_representation_size: int,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
        device: torch.device | str = "cuda",
        negative_slope: float = 0.01,
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.encoder_representation_size = encoder_representation_size
        self.activation = nn.LeakyReLU(negative_slope=negative_slope, inplace=False)

        # Two parallel towers (A and B)
        self.a_layers = nn.ModuleList()
        self.b_layers = nn.ModuleList()
        for in_size, out_size in itertools.pairwise(
            [encoder_representation_size, *dense_layer_sizes],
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

    def _unpack_input(
        self,
        x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor] | dict,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Accepts:
          • tuple/list: (A, B)
          • single Tensor: last dim must be 2 * encoder_representation_size, split into (A, B)
          • dict with keys "A" and "B" (for backward compatibility)
        Returns two tensors (A, B).
        """
        if isinstance(x, (tuple, list)) and len(x) == 2:
            A, B = x
        elif isinstance(x, dict) and "A" in x and "B" in x:
            A, B = x["A"], x["B"]
        elif isinstance(x, torch.Tensor):
            feat_dim = x.size(-1)
            expected = 2 * self.encoder_representation_size
            if feat_dim != expected:
                raise ValueError(
                    f"When passing a single Tensor, expected last dim {expected} "
                    f"(concat of A and B), but got {feat_dim}.",
                )
            A, B = torch.split(x, self.encoder_representation_size, dim=-1)
        else:
            raise TypeError(
                "Input must be a tuple/list of two tensors, a single concatenated tensor, or a dict with keys 'A' and 'B'.",
            )
        return A.to(self.device), B.to(self.device)

    def forward(
        self,
        x: torch.Tensor | list[torch.Tensor] | tuple[torch.Tensor, torch.Tensor] | dict,
    ) -> torch.Tensor:
        A, B = self._unpack_input(x)

        a_h = self._forward_tower(A, self.a_layers)
        b_h = self._forward_tower(B, self.b_layers)

        h = torch.cat((a_h, b_h), dim=-1)
        out = self.head_classifier(h)  # shape: (batch, 1)
        return out.squeeze(-1)  # shape: (batch,)
