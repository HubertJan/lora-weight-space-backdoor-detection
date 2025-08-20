import torch


def move_to_gpu(torch_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: v.to("cuda") for k, v in torch_dict.items()}
