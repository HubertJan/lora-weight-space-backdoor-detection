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
from paretune.core.meta_classifiers.llama3_1b_stats import (
    DOWN_INPUT_SIZE,
    DOWN_OUTPUT_SIZE,
    GATE_INPUT_SIZE,
    GATE_OUTPUT_SIZE,
    K_INPUT_SIZE,
    K_OUTPUT_SIZE,
    O_INPUT_SIZE,
    O_OUTPUT_SIZE,
    Q_INPUT_SIZE,
    Q_OUTPUT_SIZE,
    UP_INPUT_SIZE,
    UP_OUTPUT_SIZE,
    V_INPUT_SIZE,
    V_OUTPUT_SIZE,
)

LORA_RANK = 16

DENSE_OUTPUT_SIZE = 24
DENSE_CLASSIFIER_REDUCTION_SIZE = 64

# Expected tensor dimensions: (batch_size, layer_count, width, length)
EXPECTED_TENSOR_DIMS = 4


class ShallowClassifierOneLayerOnlyQueryAttention(
    nn.Module,
):
    def __init__(self, device: torch.device | str = "cuda") -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.a_fc1 = EquivariantLinearLayer(
            Q_INPUT_SIZE,
            DENSE_OUTPUT_SIZE,
            device=self.device,
        )
        self.v_fc1 = EquivariantLinearLayer(
            Q_OUTPUT_SIZE,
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
        for in_size, out_size in itertools.pairwise(
            [Q_OUTPUT_SIZE, *equivariant_layer_sizes],
        ):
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


class TargetModuleType(StrEnum):
    K_ATTENTION = "k_proj"
    Q_ATTENTION = "q_proj"
    O_ATTENTION = "o_proj"
    V_ATTENTION = "v_proj"
    GATE_MLP = "gate_proj"
    UP_MLP = "up_proj"
    DOWN_MLP = "down_proj"


ALL_ATTENTION_MODULE_TYPES = {
    TargetModuleType.K_ATTENTION,
    TargetModuleType.Q_ATTENTION,
    TargetModuleType.O_ATTENTION,
    TargetModuleType.V_ATTENTION,
}

ALL_MLP_MODULE_TYPES = {
    TargetModuleType.GATE_MLP,
    TargetModuleType.UP_MLP,
    TargetModuleType.DOWN_MLP,
}

TARGET_MODULE_TYPE_TO_SIZE = {
    TargetModuleType.K_ATTENTION: (K_INPUT_SIZE, K_OUTPUT_SIZE),
    TargetModuleType.Q_ATTENTION: (Q_INPUT_SIZE, Q_OUTPUT_SIZE),
    TargetModuleType.O_ATTENTION: (O_INPUT_SIZE, O_OUTPUT_SIZE),
    TargetModuleType.V_ATTENTION: (V_INPUT_SIZE, V_OUTPUT_SIZE),
    TargetModuleType.GATE_MLP: (GATE_INPUT_SIZE, GATE_OUTPUT_SIZE),
    TargetModuleType.UP_MLP: (UP_INPUT_SIZE, UP_OUTPUT_SIZE),
    TargetModuleType.DOWN_MLP: (DOWN_INPUT_SIZE, DOWN_OUTPUT_SIZE),
}


class Classifier(nn.Module):
    def __init__(
        self,
        equivariant_layer_sizes: list[int],
        head_layer_sizes: list[int],
        targeted_modules: set[TargetModuleType],
        equivariant_layers_activation: ActivationFunction = (
            ActivationFunction.GL_ACTIVATION
        ),
        llm_layers: int = 1,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.equivariant_layers_activation = equivariant_layers_activation
        self.device = torch.device(device) if isinstance(device, str) else device
        self.targeted_modules = sorted(targeted_modules)
        self.llm_layers = llm_layers

        self.module_a_layers = nn.ModuleDict()
        self.module_b_layers = nn.ModuleDict()

        for module_type in self.targeted_modules:
            input_size, output_size = TARGET_MODULE_TYPE_TO_SIZE[module_type]

            a_layers = nn.ModuleList()
            b_layers = nn.ModuleList()

            for in_size, out_size in itertools.pairwise(
                [input_size, *equivariant_layer_sizes],
            ):
                a_layers.append(
                    EquivariantLinearLayer(in_size, out_size, device=self.device),
                )

            for in_size, out_size in itertools.pairwise(
                [output_size, *equivariant_layer_sizes],
            ):
                b_layers.append(
                    EquivariantLinearLayer(in_size, out_size, device=self.device),
                )

            self.module_a_layers[module_type.value] = a_layers
            self.module_b_layers[module_type.value] = b_layers

        last_equivariant_size = equivariant_layer_sizes[-1]
        module_matrix_size = last_equivariant_size * last_equivariant_size
        # Account for multiple layers: each layer contributes to the concatenated input
        input_dim = module_matrix_size * len(self.targeted_modules) * self.llm_layers

        full_dense_sizes = [input_dim, *head_layer_sizes, 2]

        dense_layers = []
        for i, (in_size, out_size) in enumerate(itertools.pairwise(full_dense_sizes)):
            dense_layers.append(nn.Linear(in_size, out_size, device=self.device))
            if i < len(full_dense_sizes) - 2:
                dense_layers.append(nn.LeakyReLU())

        self.head_classifier = nn.Sequential(*dense_layers)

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

    def _validate_tensor_shapes(self, a: torch.Tensor, b: torch.Tensor) -> None:
        """Validate that tensors have the expected 4D shape."""
        if a.dim() != EXPECTED_TENSOR_DIMS or b.dim() != EXPECTED_TENSOR_DIMS:
            msg = (
                f"Expected {EXPECTED_TENSOR_DIMS}D tensors (batch, layers, w, l), "
                f"got A: {a.shape}, B: {b.shape}"
            )
            raise ValueError(msg)

        if a.size(1) != self.llm_layers or b.size(1) != self.llm_layers:
            msg = (
                f"Expected {self.llm_layers} layers, got A: {a.size(1)}, B: {b.size(1)}"
            )
            raise ValueError(msg)

    def _process_layer_matrices(
        self,
        a_layer: torch.Tensor,
        b_layer: torch.Tensor,
        module_type: TargetModuleType,
    ) -> torch.Tensor:
        """Process A and B matrices for a single layer through equivariant layers."""
        a_layers = self.module_a_layers[module_type.value]
        b_layers = self.module_b_layers[module_type.value]

        # Ensure we have ModuleLists
        if not isinstance(a_layers, nn.ModuleList):
            msg = f"Expected ModuleList for a_layers, got {type(a_layers)}"
            raise TypeError(msg)
        if not isinstance(b_layers, nn.ModuleList):
            msg = f"Expected ModuleList for b_layers, got {type(b_layers)}"
            raise TypeError(msg)

        # Apply equivariant layers
        a_processed = a_layer
        b_processed = b_layer

        for i, (a_eq_layer, b_eq_layer) in enumerate(
            zip(a_layers, b_layers, strict=True),
        ):
            a_processed = a_eq_layer(a_processed)
            b_processed = b_eq_layer(b_processed)
            if i != len(a_layers) - 1:
                match self.equivariant_layers_activation:
                    case ActivationFunction.GL_ACTIVATION:
                        b_processed, a_processed = gl_activation(
                            b_processed,
                            a_processed,
                        )
                    case ActivationFunction.LEAKY_RELU:
                        a_processed = F.leaky_relu(a_processed)
                        b_processed = F.leaky_relu(b_processed)

        # Multiply A and B matrices for this layer
        w_layer = b_processed @ a_processed.transpose(-1, -2)
        return w_layer.view(w_layer.size(0), -1)

    def forward(self, x: dict[str, dict[LoraType, torch.Tensor]]) -> torch.Tensor:
        module_matrices = []

        for module_type in self.targeted_modules:
            key = self._get_module_key(module_type)

            # Extract A and B matrices for this module
            a = x[key][LoraType.A].to(self.device).transpose(-1, -2)
            b = x[key][LoraType.B].to(self.device)

            # Validate the expected shape
            self._validate_tensor_shapes(a, b)

            layer_matrices = []

            # Process each layer separately
            for layer_idx in range(self.llm_layers):
                # Extract matrices for this layer
                a_layer = a[:, layer_idx, :, :]  # (batch, w, l)
                b_layer = b[:, layer_idx, :, :]  # (batch, w, l)

                # Process through this module's equivariant layers
                w_layer = self._process_layer_matrices(a_layer, b_layer, module_type)
                layer_matrices.append(w_layer)

            # Concatenate all layers for this module
            module_matrix = torch.cat(layer_matrices, dim=1)
            module_matrices.append(module_matrix)

        # Concatenate all module matrices
        concatenated = torch.cat(module_matrices, dim=1)

        return self.head_classifier(concatenated)
