from typing import TypeVar

import torch

T = TypeVar("T")


def move_to_device(
    torch_dict: dict[T, torch.Tensor],
    device: str,
) -> dict[T, torch.Tensor]:
    return {k: v.to(device) for k, v in torch_dict.items()}
