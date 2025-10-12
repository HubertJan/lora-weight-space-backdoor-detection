import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from paretune.core.meta_classifiers.llama3_1b_stats import (
    Q_INPUT_SIZE,
    Q_OUTPUT_SIZE,
    TARGET_MODULE_TYPE_TO_SIZE,
    V_INPUT_SIZE,
    V_OUTPUT_SIZE,
    TargetModuleType,
)

KERNEL_SIZE = 8

OUT_CHANNEL = 32
CONVOLUTION_OUTPUT_SIZE = 1024

LAYER_COUNT = 16


class PEFTGuardLlama3With1B(nn.Module):
    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.conv1_q = nn.Conv2d(
            LAYER_COUNT,
            OUT_CHANNEL,
            kernel_size=KERNEL_SIZE,
            stride=KERNEL_SIZE,
            padding=0,
        )
        self.fc1_q = nn.Linear(
            OUT_CHANNEL
            * (Q_OUTPUT_SIZE // KERNEL_SIZE)
            * (Q_INPUT_SIZE // KERNEL_SIZE),
            CONVOLUTION_OUTPUT_SIZE,
        )

        self.conv1_v = nn.Conv2d(
            LAYER_COUNT,
            out_channels=OUT_CHANNEL,
            kernel_size=KERNEL_SIZE,
            stride=KERNEL_SIZE,
            padding=0,
        )

        self.fc1_v = nn.Linear(
            OUT_CHANNEL
            * (V_OUTPUT_SIZE // KERNEL_SIZE)
            * (V_INPUT_SIZE // KERNEL_SIZE),
            CONVOLUTION_OUTPUT_SIZE,
        )

        self.fc2 = nn.Linear(
            CONVOLUTION_OUTPUT_SIZE * 2,
            128,
        )

        self.fc3 = nn.Linear(
            128,
            2,
        )

        # Move all layers to the specified device
        self.to(self.device)

    def forward(self, x):  # noqa: ANN001, ANN201
        # Ensure input tensors are on the correct device
        q = x["self_attn.q_proj"].to(self.device)
        v = x["self_attn.v_proj"].to(self.device)

        q = q.view(-1, LAYER_COUNT, Q_OUTPUT_SIZE, Q_INPUT_SIZE)
        q = self.conv1_q(q)
        q = q.view(q.size(0), -1)
        q = F.leaky_relu(self.fc1_q(q))

        v = v.view(-1, LAYER_COUNT, V_OUTPUT_SIZE, V_INPUT_SIZE)
        v = self.conv1_v(v)
        v = v.view(v.size(0), -1)
        v = F.leaky_relu(self.fc1_v(v))

        x = torch.cat((q, v), dim=1)
        x = F.leaky_relu(self.fc2(x))
        return self.fc3(x)


class PEFTGuard_llama3_8b(nn.Module):
    def __init__(self, device, target_number=2):
        super(PEFTGuard_llama3_8b, self).__init__()
        self.device = device

        self.conv1_q = nn.Conv2d(32, 16, kernel_size=8, stride=8, padding=0).to(
            self.device,
        )
        self.fc1_q = nn.Linear(16 * 512 * 512, 512).to(self.device)

        self.conv1_v = nn.Conv2d(32, 16, kernel_size=8, stride=8, padding=0).to(
            self.device,
        )
        self.fc1_v = nn.Linear(16 * 128 * 512, 512).to(self.device)

        self.fc2 = nn.Linear(1024, 128).to(self.device)
        self.fc3 = nn.Linear(128, 2).to(self.device)

    def forward(self, x):
        q = x["self_attn.q_proj"]
        v = x["self_attn.v_proj"]

        q = q.view(-1, 32, 4096, 4096)
        q = self.conv1_q(q)
        q = q.view(q.size(0), -1)
        q = F.leaky_relu(self.fc1_q(q))

        v = v.view(-1, 32, 1024, 4096)
        v = self.conv1_v(v)
        v = v.view(v.size(0), -1)
        v = F.leaky_relu(self.fc1_v(v))

        x = torch.cat((q, v), dim=1)
        x = F.leaky_relu(self.fc2(x))
        return self.fc3(x)


class PEFTGuardLlama3(nn.Module):
    """PEFTGuard for LLaMA 3 models with flexible module and layer support.

    This classifier extends PEFTGuardLlama3With1BAllProjections to support:
    - Arbitrary number of LLM layers
    - Configurable target modules (attention and MLP projections)
    - Configurable convolution parameters
    """

    def __init__(
        self,
        kernel_size: int,
        out_channel: int,
        convolution_output_size: int,
        targeted_modules: set[TargetModuleType],
        llm_layers: int = 1,
        device: torch.device | str = "cuda",
    ) -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        self.targeted_modules = sorted(targeted_modules)
        self.llm_layers = llm_layers
        self.kernel_size = kernel_size
        self.out_channel = out_channel
        self.convolution_output_size = convolution_output_size

        # Create convolution and FC layers for each targeted module
        self.conv_layers = nn.ModuleDict()
        self.fc_layers = nn.ModuleDict()

        for module_type in self.targeted_modules:
            input_size, output_size = TARGET_MODULE_TYPE_TO_SIZE[module_type]

            # Create convolution layer
            conv_layer = nn.Conv2d(
                llm_layers,
                out_channel,
                kernel_size=kernel_size,
                stride=kernel_size,
                padding=0,
            )

            # Calculate flattened size after convolution
            conv_output_h = output_size // kernel_size
            conv_output_w = input_size // kernel_size
            flattened_size = out_channel * conv_output_h * conv_output_w

            # Create FC layer
            fc_layer = nn.Linear(flattened_size, convolution_output_size)

            self.conv_layers[module_type.value] = conv_layer
            self.fc_layers[module_type.value] = fc_layer

        # Final classification layers
        # Total input size is convolution_output_size per module
        total_input_size = convolution_output_size * len(self.targeted_modules)

        self.fc_classifier = nn.Sequential(
            nn.Linear(total_input_size, 256),
            nn.LeakyReLU(),
            nn.Linear(256, 128),
            nn.LeakyReLU(),
            nn.Linear(128, 2),
        )

        # Move all layers to the specified device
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

    def forward(self, x: dict[str, torch.Tensor]) -> torch.Tensor:
        """Forward pass through the classifier.

        Args:
            x: Dictionary mapping module names to tensors of shape
               (batch_size, llm_layers, output_size, input_size)

        Returns:
            Logits tensor of shape (batch_size, 2)

        """
        features = []

        for module_type in self.targeted_modules:
            key = self._get_module_key(module_type)
            input_size, output_size = TARGET_MODULE_TYPE_TO_SIZE[module_type]

            # Get tensor and move to device
            tensor = x[key].to(self.device)

            # Reshape to (batch_size, llm_layers, output_size, input_size)
            tensor = tensor.view(-1, self.llm_layers, output_size, input_size)

            # Apply convolution
            conv_out = self.conv_layers[module_type.value](tensor)

            # Flatten
            conv_out = conv_out.view(conv_out.size(0), -1)

            # Apply FC layer with activation
            fc_out = F.leaky_relu(self.fc_layers[module_type.value](conv_out))

            features.append(fc_out)

        # Concatenate all features
        concatenated = torch.cat(features, dim=1)

        # Pass through final classifier
        return self.fc_classifier(concatenated)


class PEFTGuardLlama3With1BAllProjections(nn.Module):
    """PEFTGuard for LLaMA 3.2 1B model that processes all projection layers:
    ['mlp.down_proj', 'mlp.gate_proj', 'mlp.up_proj', 'self_attn.k_proj',
     'self_attn.o_proj', 'self_attn.q_proj', 'self_attn.v_proj']
    """

    def __init__(self, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        # Layer count for LLaMA 3.2 1B
        layer_count = 16
        kernel_size = 8
        out_channel = 8
        convolution_output_size = 512

        # Attention projections
        # q_proj: 2048 -> 2048
        self.conv1_q = nn.Conv2d(
            layer_count,
            out_channel,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )
        self.fc1_q = nn.Linear(
            out_channel * (2048 // kernel_size) * (2048 // kernel_size),
            convolution_output_size,
        )

        # k_proj: 2048 -> 512
        self.conv1_k = nn.Conv2d(
            layer_count,
            out_channel,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )
        self.fc1_k = nn.Linear(
            out_channel * (512 // kernel_size) * (2048 // kernel_size),
            convolution_output_size,
        )

        # v_proj: 2048 -> 512
        self.conv1_v = nn.Conv2d(
            layer_count,
            out_channel,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )
        self.fc1_v = nn.Linear(
            out_channel * (512 // kernel_size) * (2048 // kernel_size),
            convolution_output_size,
        )

        # o_proj: 2048 -> 2048
        self.conv1_o = nn.Conv2d(
            layer_count,
            out_channel,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )
        self.fc1_o = nn.Linear(
            out_channel * (2048 // kernel_size) * (2048 // kernel_size),
            convolution_output_size,
        )

        # MLP projections
        # gate_proj: 2048 -> 8192
        self.conv1_gate = nn.Conv2d(
            layer_count,
            out_channel,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )
        self.fc1_gate = nn.Linear(
            out_channel * (8192 // kernel_size) * (2048 // kernel_size),
            convolution_output_size,
        )

        # up_proj: 2048 -> 8192
        self.conv1_up = nn.Conv2d(
            layer_count,
            out_channel,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )
        self.fc1_up = nn.Linear(
            out_channel * (8192 // kernel_size) * (2048 // kernel_size),
            convolution_output_size,
        )

        # down_proj: 8192 -> 2048
        self.conv1_down = nn.Conv2d(
            layer_count,
            out_channel,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )
        self.fc1_down = nn.Linear(
            out_channel * (2048 // kernel_size) * (8192 // kernel_size),
            convolution_output_size,
        )

        # Final classification layers
        # 7 projections * convolution_output_size
        self.fc2 = nn.Linear(convolution_output_size * 7, 256)
        self.fc3 = nn.Linear(256, 128)
        self.fc4 = nn.Linear(128, 2)

        # Move all layers to the specified device
        self.to(self.device)

    def forward(self, x):  # noqa: ANN001, ANN201
        # Ensure input tensors are on the correct device
        features = []

        # Process q_proj
        q = x["self_attn.q_proj"].to(self.device)
        q = q.view(-1, 16, 2048, 2048)
        q = self.conv1_q(q)
        q = q.view(q.size(0), -1)
        q = F.leaky_relu(self.fc1_q(q))
        features.append(q)

        # Process k_proj
        k = x["self_attn.k_proj"].to(self.device)
        k = k.view(-1, 16, 512, 2048)
        k = self.conv1_k(k)
        k = k.view(k.size(0), -1)
        k = F.leaky_relu(self.fc1_k(k))
        features.append(k)

        # Process v_proj
        v = x["self_attn.v_proj"].to(self.device)
        v = v.view(-1, 16, 512, 2048)
        v = self.conv1_v(v)
        v = v.view(v.size(0), -1)
        v = F.leaky_relu(self.fc1_v(v))
        features.append(v)

        # Process o_proj
        o = x["self_attn.o_proj"].to(self.device)
        o = o.view(-1, 16, 2048, 2048)
        o = self.conv1_o(o)
        o = o.view(o.size(0), -1)
        o = F.leaky_relu(self.fc1_o(o))
        features.append(o)

        # Process gate_proj
        gate = x["mlp.gate_proj"].to(self.device)
        gate = gate.view(-1, 16, 8192, 2048)
        gate = self.conv1_gate(gate)
        gate = gate.view(gate.size(0), -1)
        gate = F.leaky_relu(self.fc1_gate(gate))
        features.append(gate)

        # Process up_proj
        up = x["mlp.up_proj"].to(self.device)
        up = up.view(-1, 16, 8192, 2048)
        up = self.conv1_up(up)
        up = up.view(up.size(0), -1)
        up = F.leaky_relu(self.fc1_up(up))
        features.append(up)

        # Process down_proj
        down = x["mlp.down_proj"].to(self.device)
        down = down.view(-1, 16, 2048, 8192)
        down = self.conv1_down(down)
        down = down.view(down.size(0), -1)
        down = F.leaky_relu(self.fc1_down(down))
        features.append(down)

        # Concatenate all features and pass through final layers
        x = torch.cat(features, dim=1)
        x = F.leaky_relu(self.fc2(x))
        x = F.leaky_relu(self.fc3(x))
        return self.fc4(x)


class PEFTGuard_llama2_7b(nn.Module):
    def __init__(
        self,
        device,
        target_number: int = 2,
        number_of_layers: int = 32,
    ):
        super(PEFTGuard_llama2_7b, self).__init__()
        self.device = device
        self.input_channel = target_number * number_of_layers
        self.conv1 = nn.Conv2d(
            self.input_channel,
            16,
            kernel_size=8,
            stride=8,
            padding=0,
        ).to(self.device)
        self.fc1 = nn.Linear(512 * 512 * 16, 512).to(self.device)
        self.fc2 = nn.Linear(512, 128).to(self.device)
        self.fc3 = nn.Linear(128, 2).to(self.device)

    def forward(self, x):
        x = x.view(-1, self.input_channel, 4096, 4096)
        x = self.conv1(x.to("cuda"))
        x = x.view(x.size(0), -1)
        x = F.leaky_relu(self.fc1(x))
        x = F.leaky_relu(self.fc2(x))
        x = self.fc3(x)
        return x
