import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
Q_INPUT_SIZE = 2048
Q_OUTPUT_SIZE = 2048

KERNEL_SIZE = 8

OUT_CHANNEL = 8

CONVOLUTION_OUTPUT_SIZE = 512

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
            8 * (Q_OUTPUT_SIZE // KERNEL_SIZE) * (Q_INPUT_SIZE // KERNEL_SIZE),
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
            8 * (V_OUTPUT_SIZE // KERNEL_SIZE) * (V_INPUT_SIZE // KERNEL_SIZE),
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


class PEFTGuard_llama2_7b(nn.Module):
    def __init__(self, device, target_number=2):
        super(PEFTGuard_llama2_7b, self).__init__()
        self.device = device
        self.input_channel = target_number * 32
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
        x = self.conv1(x)
        x = x.view(x.size(0), -1)
        x = F.leaky_relu(self.fc1(x))
        x = F.leaky_relu(self.fc2(x))
        x = self.fc3(x)
        return x
