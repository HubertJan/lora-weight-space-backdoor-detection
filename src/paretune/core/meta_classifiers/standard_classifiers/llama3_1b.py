import itertools

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    TargetModuleType,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    Q_INPUT_SIZE,
    Q_OUTPUT_SIZE,
    TARGET_MODULE_TYPE_TO_SIZE,
    V_INPUT_SIZE,
    V_OUTPUT_SIZE,
)

LAYER_COUNT = 16

LORA_RANK = 16
DENSE_OUTPUT_SIZE = 48
EXPECTED_TENSOR_DIMS = 4


class DeepClassifierVariableLayerCountQVAttention(nn.Module):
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

    def forward(self, x: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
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
                a = F.leaky_relu(a)
                b = F.leaky_relu(b)

        h = torch.cat((a, b), dim=1)

        return self.head_classifier(h)


class DeepClassifierLoraAB(nn.Module):
    def __init__(
        self,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
        targeted_modules: set[TargetModuleType],
        llm_layers: int = 1,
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
            module_sizes = TARGET_MODULE_TYPE_TO_SIZE[module]
            # Each module has two matrices (A and B), each of shape (batch, layers, w, l)
            # For each layer, the input size is module_sizes[0] * LORA_RANK
            in_size = module_sizes[0] * LORA_RANK * self.llm_layers
            # But we want to process each layer separately, then concat, so per-layer in_size:
            per_layer_in_size = module_sizes[0] * LORA_RANK

            # Build deep branch for A and B for this module (shared across layers)
            a_layers = nn.ModuleList()
            b_layers = nn.ModuleList()
            for din, dout in itertools.pairwise([
                per_layer_in_size,
                *dense_layer_sizes,
            ]):
                a_layers.append(nn.Linear(din, dout, device=self.device))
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


class LinearClassifierLoraABOneLayerOnlyQueryAttention(nn.Module):
    def __init__(
        self,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        input_dim = Q_INPUT_SIZE * LORA_RANK * 2

        self.head_classifier = nn.Linear(input_dim, 2)

        self.to(self.device)

    def forward(self, x: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
        a = x["self_attn.q_proj"]["A"].to(self.device).transpose(-1, -2)
        b = x["self_attn.q_proj"]["B"].to(self.device)

        if a.size(1) != 1 or b.size(1) != 1:
            msg = "Assumes dimension 1 is redundant"
            raise ValueError(msg)

        a = a.reshape(a.size(0), a.size(2) * a.size(3))
        b = b.reshape(b.size(0), b.size(2) * b.size(3))

        h = torch.cat((a, b), dim=1)

        return self.head_classifier(h)


class LinearClassifierOneLayerQueryAttention(nn.Module):
    def __init__(
        self,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        # Input dimension for a single layer's value matrix
        self.q_input_dim = Q_OUTPUT_SIZE * Q_INPUT_SIZE

        # Linear classifier - direct mapping from flattened value matrix to output
        self.classifier = nn.Linear(self.q_input_dim, 2, device=self.device)

        self.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = x["self_attn.q_proj"].to(self.device)

        q = q[:, 0]

        # Flatten the value matrix
        q = q.view(q.size(0), -1)

        return self.classifier(q)


class LinearClassifierLoraAB(nn.Module):
    def __init__(
        self,
        targeted_modules: set[TargetModuleType],
        llm_layers: int = 1,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.targeted_modules = sorted(targeted_modules)
        self.llm_layers = llm_layers

        # Calculate input dimension based on targeted modules and layers
        input_dim = sum([
            TARGET_MODULE_TYPE_TO_SIZE[module][i]  # pyright: ignore[reportArgumentType]
            * LORA_RANK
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
