import itertools

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    TargetModuleType,
)

LAYER_COUNT = 16

DENSE_OUTPUT_SIZE = 48
EXPECTED_TENSOR_DIMS = 4


class DeepClassifierLoraAB(nn.Module):
    def __init__(
        self,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
        targeted_modules: set[TargetModuleType],
        target_module_sizes: dict[TargetModuleType, tuple[int, int]],
        llm_layers: int = 1,
        lora_rank: int = 16,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.targeted_modules = sorted(targeted_modules)
        self.llm_layers = llm_layers

        # For each module, we create a separate deep branch for A and B
        self.a_branches = nn.ModuleDict()
        self.b_branches = nn.ModuleDict()

        for module in self.targeted_modules:
            # Get input size for this module (see LinearClassifierLoraAB)
            module_sizes = target_module_sizes[module]
            # Build deep branch for A and B for this module (shared across layers)
            a_layers = nn.ModuleList()
            b_layers = nn.ModuleList()
            for din, dout in itertools.pairwise([
                module_sizes[0] * lora_rank,
                *dense_layer_sizes,
            ]):
                a_layers.append(nn.Linear(din, dout, device=self.device))
            for din, dout in itertools.pairwise([
                module_sizes[1] * lora_rank,
                *dense_layer_sizes,
            ]):
                b_layers.append(nn.Linear(din, dout, device=self.device))
            self.a_branches[str(module)] = a_layers
            self.b_branches[str(module)] = b_layers

        # After all module/layer features are processed, we concatenate them
        # The input dim to the head is: num_modules * llm_layers * 2 * last_dense_layer_size
        last_dense_layer_size = dense_layer_sizes[-1]
        input_dim = (
            len(self.targeted_modules) * self.llm_layers * 2 * last_dense_layer_size
        )

        full_dense_sizes = [input_dim, *head_layer_sizes, 2]
        dense_layers = []
        for i, (in_size, out_size) in enumerate(itertools.pairwise(full_dense_sizes)):
            dense_layers.append(nn.Linear(in_size, out_size, device=self.device))
            if i < len(full_dense_sizes) - 2:
                dense_layers.append(nn.LeakyReLU())
        self.head_classifier = nn.Sequential(*dense_layers)
        self.to(self.device)

    def _get_module_key(self, module_type: TargetModuleType) -> str:
        mapping = {
            TargetModuleType.Q_ATTENTION: "self_attn.q_proj",
            TargetModuleType.K_ATTENTION: "self_attn.k_proj",
            TargetModuleType.V_ATTENTION: "self_attn.v_proj",
            TargetModuleType.O_ATTENTION: "self_attn.o_proj",
            TargetModuleType.GATE_MLP: "mlp.gate_proj",
            TargetModuleType.UP_MLP: "mlp.up_proj",
            TargetModuleType.DOWN_MLP: "mlp.down_proj",
        }
        if module_type not in mapping:
            msg = f"Unknown module type: {module_type}"
            raise ValueError(msg)
        return mapping[module_type]

    def forward(self, x: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
        features = []
        for module in self.targeted_modules:
            key = self._get_module_key(module)
            a = x[key]["A"].to(self.device).transpose(-1, -2)
            b = x[key]["B"].to(self.device)

            # a, b: (batch, layers, w, l)
            if a.dim() != 4 or b.dim() != 4:
                raise ValueError(
                    f"Expected 4D tensors for module {module}, got {a.shape}, {b.shape}",
                )
            if a.size(1) != self.llm_layers or b.size(1) != self.llm_layers:
                raise ValueError(
                    f"Expected {self.llm_layers} layers for module {module}, got {a.size(1)}, {b.size(1)}",
                )

            a_layers = self.a_branches[str(module)]
            b_layers = self.b_branches[str(module)]

            for layer_idx in range(self.llm_layers):
                a_layer = a[:, layer_idx, :, :]  # (batch, w, l)
                b_layer = b[:, layer_idx, :, :]  # (batch, w, l)
                a_flat = a_layer.reshape(a_layer.size(0), -1)
                b_flat = b_layer.reshape(b_layer.size(0), -1)

                # Deep branch for A
                a_out = a_flat
                b_out = b_flat
                for i, (a_layer_mod, b_layer_mod) in enumerate(
                    zip(a_layers, b_layers, strict=True),
                ):
                    a_out = a_layer_mod(a_out)
                    b_out = b_layer_mod(b_out)
                    if i != len(a_layers) - 1:
                        a_out = F.leaky_relu(a_out)
                        b_out = F.leaky_relu(b_out)
                features.append(a_out)
                features.append(b_out)

        h = torch.cat(features, dim=1)
        return self.head_classifier(h)


class LinearClassifierLoraAB(nn.Module):
    def __init__(
        self,
        targeted_modules: set[TargetModuleType],
        target_module_sizes: dict[TargetModuleType, tuple[int, int]],
        llm_layers: int = 1,
        lora_rank: int = 16,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.targeted_modules = sorted(targeted_modules)
        self.llm_layers = llm_layers

        # Calculate input dimension based on targeted modules and layers
        input_dim = sum([
            target_module_sizes[module][i]  # pyright: ignore[reportArgumentType]
            * lora_rank
            * self.llm_layers
            for module in self.targeted_modules
            for i in range(2)
        ])

        self.head_classifier = nn.Linear(input_dim, 2)

        self.to(self.device)

    def _get_module_key(self, module_type: TargetModuleType) -> str:
        """Map module type to the actual key in the input dict."""
        mapping = {
            TargetModuleType.Q_ATTENTION: "self_attn.q_proj",
            TargetModuleType.K_ATTENTION: "self_attn.k_proj",
            TargetModuleType.V_ATTENTION: "self_attn.v_proj",
            TargetModuleType.O_ATTENTION: "self_attn.o_proj",
            TargetModuleType.GATE_MLP: "mlp.gate_proj",
            TargetModuleType.UP_MLP: "mlp.up_proj",
            TargetModuleType.DOWN_MLP: "mlp.down_proj",
        }
        if module_type not in mapping:
            msg = f"Unknown module type: {module_type}"
            raise ValueError(msg)
        return mapping[module_type]

    def forward(self, x: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
        module_features = []

        for module_type in self.targeted_modules:
            key = self._get_module_key(module_type)

            # Extract A and B matrices for this module
            a = x[key]["A"].to(self.device).transpose(-1, -2)
            b = x[key]["B"].to(self.device)

            # Validate tensor shapes
            if a.dim() != EXPECTED_TENSOR_DIMS or b.dim() != EXPECTED_TENSOR_DIMS:
                msg = (
                    f"Expected {EXPECTED_TENSOR_DIMS}D tensors "
                    f"(batch, layers, w, l), got A: {a.shape}, B: {b.shape}"
                )
                raise ValueError(msg)

            if a.size(1) != self.llm_layers or b.size(1) != self.llm_layers:
                msg = (
                    f"Expected {self.llm_layers} layers, "
                    f"got A: {a.size(1)}, B: {b.size(1)}"
                )
                raise ValueError(msg)

            layer_features = []

            # Process each layer separately
            for layer_idx in range(self.llm_layers):
                # Extract matrices for this layer
                a_layer = a[:, layer_idx, :, :]  # (batch, w, l)
                b_layer = b[:, layer_idx, :, :]  # (batch, w, l)

                # Flatten and concatenate A and B for this layer
                a_flat = a_layer.reshape(a_layer.size(0), -1)
                b_flat = b_layer.reshape(b_layer.size(0), -1)
                layer_feature = torch.cat((a_flat, b_flat), dim=1)
                layer_features.append(layer_feature)

            # Concatenate all layers for this module
            module_feature = torch.cat(layer_features, dim=1)
            module_features.append(module_feature)

        # Concatenate all module features
        h = torch.cat(module_features, dim=1)

        return self.head_classifier(h)
