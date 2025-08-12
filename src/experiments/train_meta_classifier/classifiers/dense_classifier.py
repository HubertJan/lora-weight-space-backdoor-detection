import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
Q_INPUT_SIZE = 2048
Q_OUTPUT_SIZE = 2048

LAYER_COUNT = 16

DENSE_OUTPUT_SIZE = 48

# Constants for tensor dimension checks
MIN_TENSOR_DIMS = 2


class ClassifierDenseOnlyQVAttentionLlama3With1B(nn.Module):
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


class ClassifierLinearSingleLayerValueOnlyLlama3(nn.Module):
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


class ClassifierDenseVariableLayerCountOnlyQVAttentionLlama3With1B(nn.Module):
    def __init__(self, layer_count: int, device: torch.device | str = "cpu") -> None:
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device

        self.q_input_dim = layer_count * Q_OUTPUT_SIZE * Q_INPUT_SIZE
        self.v_input_dim = layer_count * V_OUTPUT_SIZE * V_INPUT_SIZE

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
