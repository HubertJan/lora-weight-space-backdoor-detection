import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from paretune.core.meta_classifiers.llama3_1b_stats import (
    TargetModuleType,
)

KERNEL_SIZE = 32

OUT_CHANNEL = 32
CONVOLUTION_OUTPUT_SIZE = 1024

LAYER_COUNT = 16


class PEFTGuard(nn.Module):
    """Classifier that processes LoRA matrices using CNN and fully connected layers.

    This architecture applies 2D convolutions to the LoRA A and B matrices from
    targeted modules, then flattens and processes them through fully connected layers.
    """

    def __init__(
        self,
        targeted_modules: set[TargetModuleType],
        target_module_sizes: dict[TargetModuleType, tuple[int, int]],
        llm_layers: int = 1,
        lora_rank: int = 16,
        device: torch.device | str = "cpu",
        kernel_size: int | None = None,
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.targeted_modules = sorted(targeted_modules)
        self.llm_layers = llm_layers
        self.lora_rank = lora_rank
        self.target_module_sizes = target_module_sizes

        # Constants for convolution architecture
        self.out_channel = OUT_CHANNEL
        self.kernel_size = kernel_size if kernel_size else KERNEL_SIZE
        self.conv_output_size = CONVOLUTION_OUTPUT_SIZE

        # Create convolutional and FC layers for each targeted module
        self.module_convs = nn.ModuleDict()
        self.module_fcs = nn.ModuleDict()

        for module_type in self.targeted_modules:
            module_name = self._get_module_safe_name(module_type)
            output_size, input_size = target_module_sizes[module_type]

            # Convolutional layer for this module
            self.module_convs[module_name] = nn.Conv2d(
                in_channels=llm_layers,
                out_channels=self.out_channel,
                kernel_size=self.kernel_size,
                stride=self.kernel_size,
                padding=0,
            )

            # Calculate flattened size after convolution
            conv_h = (output_size - self.kernel_size) // self.kernel_size + 1
            conv_w = (input_size - self.kernel_size) // self.kernel_size + 1
            flattened_size = self.out_channel * conv_h * conv_w

            # Fully connected layer to reduce dimensionality
            self.module_fcs[module_name] = nn.Linear(
                flattened_size,
                self.conv_output_size,
            )

        # Final classification layers
        total_features = len(self.targeted_modules) * self.conv_output_size
        self.fc2 = nn.Linear(total_features, 128)
        self.fc3 = nn.Linear(128, 2)

        self.to(self.device)

    def _get_module_safe_name(self, module_type: TargetModuleType) -> str:
        """Get a safe string name for ModuleDict key."""
        return str(module_type).replace(".", "_")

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

    def _multiply_lora_matrices(
        self,
        lora_dict: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        """Multiply LoRA A and B matrices to reconstruct the weight update.

        Args:
            lora_dict: Dictionary containing 'A' and 'B' tensors
                - 'A': LoRA A matrix with shape (batch, layers, rank, out_size)
                - 'B': LoRA B matrix with shape (batch, layers, rank, in_size)

        Returns:
            Reconstructed weight matrix with shape (batch, layers, out_size, in_size)

        """
        a = lora_dict["A"].to(device=self.device)
        b = lora_dict["B"].to(self.device)
        return torch.matmul(b, a)

    def forward(self, x: dict[str, dict[str, torch.Tensor]]) -> torch.Tensor:
        """Forward pass through the network.

        Args:
            x: Dictionary mapping module keys to dictionaries containing 'A' and 'B' tensors
               Each tensor has shape (batch, layers, width, length)

        Returns:
            Logits tensor of shape (batch, 2)

        """
        module_features = []

        for module_type in self.targeted_modules:
            key = self._get_module_key(module_type)
            safe_name = self._get_module_safe_name(module_type)

            # Multiply A and B to get the full weight matrix
            combined = self._multiply_lora_matrices(x[key])

            # Validate shapes
            if combined.dim() != 4:
                msg = f"Expected 4D tensor (batch, layers, out, in), got: {combined.shape}"
                raise ValueError(msg)

            if combined.size(1) != self.llm_layers:
                msg = f"Expected {self.llm_layers} layers, got: {combined.size(1)}"
                raise ValueError(msg)

            # Apply convolution: (batch, layers, height, width) -> (batch, channels, h', w')
            conv_out = self.module_convs[safe_name](combined)

            # Flatten: (batch, channels, h', w') -> (batch, channels * h' * w')
            flattened = conv_out.view(conv_out.size(0), -1)

            # Apply FC with activation
            module_feature = F.leaky_relu(self.module_fcs[safe_name](flattened))
            module_features.append(module_feature)

        # Concatenate all module features
        combined_features = torch.cat(module_features, dim=1)

        # Final classification layers
        r = F.leaky_relu(self.fc2(combined_features))
        return self.fc3(r)
