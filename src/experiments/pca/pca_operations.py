import math

import torch

from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.core.utils.cuda import move_to_device


def flatten_lora_dict_weights(
    x: dict[LoraType, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    a = x[LoraType.A].transpose(-1, -2)
    b = x[LoraType.B]

    a = a.reshape(a.size(0), a.size(1) * a.size(2))
    b = b.reshape(a.size(0), b.size(1) * b.size(2))

    return a, b


def flatten_composed_multiple_lora_components(
    samples: dict[str, dict[LoraType, torch.Tensor]],
    module_types: set[Llama3ModuleType],
    device: str,
) -> torch.Tensor:
    flattened_modules = []
    for module_type in sorted(module_types):
        flatten_module = flatten_composed_lora_dict_weights(
            move_to_device(samples[str(module_type)], device),
        )
        flattened_modules.append(flatten_module)
    print(f"Dim {flattened_modules[0].dim()}")
    if flattened_modules[0].dim() == 1:
        return torch.cat(flattened_modules, dim=0)
    return torch.cat(tensors=flattened_modules, dim=1)


def flatten_composed_lora_dict_weights(
    x: dict[LoraType, torch.Tensor],
) -> torch.Tensor:
    a = x[LoraType.A]
    b = x[LoraType.B]

    w = b @ a
    if w.dim() == 3:
        return w.reshape(w.size(0) * w.size(1) * w.size(2))
    return w.reshape(w.size(0), w.size(1) * w.size(2) * w.size(3))


def fit_pca(X: torch.Tensor, *, whiten: bool = False) -> dict:  # noqa: N803
    assert X.dim() == 2  # noqa: PLR2004, S101
    n = X.shape[0]

    mu = X.mean(0, keepdim=True)
    Xc = X - mu

    U, S, Vh = torch.linalg.svd(Xc.cpu(), full_matrices=False)

    W = Vh.T
    state = {
        "mean": mu.squeeze(0),  # (D,)
        "W": W,  # (D, k)
        "n_samples": int(n),
        "whiten": bool(whiten),
    }
    if whiten:
        # eigenvalues of covariance = (S**2) / (N - 1)
        # whitening divisor = sqrt(eig) = S / sqrt(N-1)
        scale = S / math.sqrt(max(n - 1, 1))
        state["scale"] = scale  # (k,)
    return state
