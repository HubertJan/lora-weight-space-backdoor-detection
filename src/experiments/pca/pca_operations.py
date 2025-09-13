import math

import torch

from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)


def flatten_lora_dict_weights(
    x: dict[LoraType, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    a = x[LoraType.A].to("cuda").transpose(-1, -2)
    b = x[LoraType.B].to("cuda")

    a = a.reshape(a.size(0), a.size(1) * a.size(2))
    b = b.reshape(a.size(0), b.size(1) * b.size(2))

    return a, b


def flatten_composed_lora_dict_weights(
    x: dict[LoraType, torch.Tensor],
) -> torch.Tensor:
    a = x[LoraType.A].to("cuda")
    b = x[LoraType.B].to("cuda")

    w = b @ a

    return w.reshape(w.size(0), w.size(1) * w.size(2))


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
