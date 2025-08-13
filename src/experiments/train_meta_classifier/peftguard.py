import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
Q_INPUT_SIZE = 2048
Q_OUTPUT_SIZE = 2048

KERNEL_SIZE = 4

OUT_CHANNEL = 16

CONVOLUTION_OUTPUT_SIZE = 512

LAYER_COUNT = 16


class PEFTGuardLlama3With1B(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        # Device placement will be handled by DataParallel/DistributedDataParallel

        self.conv1_q = nn.Conv2d(
            LAYER_COUNT,
            OUT_CHANNEL,
            kernel_size=KERNEL_SIZE,
            stride=KERNEL_SIZE,
            padding=0,
        )
        self.fc1_q = nn.Linear(
            16 * (Q_OUTPUT_SIZE // KERNEL_SIZE) * (Q_INPUT_SIZE // KERNEL_SIZE),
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
            16 * (V_OUTPUT_SIZE // KERNEL_SIZE) * (V_INPUT_SIZE // KERNEL_SIZE),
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

    def forward(self, x):  # noqa: ANN001, ANN201
        q = x["self_attn.q_proj"]
        v = x["self_attn.v_proj"]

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


def setup_multi_gpu_model(model, device_ids=None):
    """Set up the model for multi-GPU training.

    Args:
        model: The PEFTGuardLlama3With1B model instance
        device_ids: List of GPU device IDs to use. If None, uses all available GPUs.

    Returns:
        model: Model wrapped with DataParallel for multi-GPU training
        device: Primary device for moving data

    """
    if not torch.cuda.is_available():
        msg = "CUDA is not available. Multi-GPU training requires CUDA."
        raise RuntimeError(msg)

    # Get available GPUs
    num_gpus = torch.cuda.device_count()
    if num_gpus < 2:
        print(
            f"Warning: Only {num_gpus} GPU(s) available. Multi-GPU training requires at least 2 GPUs.",
        )
        device = torch.device("cuda:0")
        return model.to(device), device

    if device_ids is None:
        device_ids = list(range(num_gpus))

    print(f"Setting up multi-GPU training on {len(device_ids)} GPUs: {device_ids}")

    # Move model to primary device
    primary_device = torch.device(f"cuda:{device_ids[0]}")
    model = model.to(primary_device)

    # Wrap with DataParallel
    model = torch.nn.DataParallel(model, device_ids=device_ids)

    return model, primary_device


def get_model_memory_usage():
    """Get current GPU memory usage for debugging."""
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1024**3  # GB
            reserved = torch.cuda.memory_reserved(i) / 1024**3  # GB
            print(f"GPU {i}: {allocated:.2f}GB allocated, {reserved:.2f}GB reserved")
    else:
        print("CUDA not available")


# Example usage:
# model = PEFTGuardLlama3With1B()
# model, device = setup_multi_gpu_model(model)
#
# # During training, make sure your data is on the correct device:
# # inputs = {k: v.to(device) for k, v in inputs.items()}
# # outputs = model(inputs)
