import math
from datetime import UTC, datetime
from pathlib import Path

import torch

from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.adapter_experiments.dataset_config import DatasetConfig
from paretune.storage.paths import _RESOURCES_PATH


def compute_query_attention_pca(
    name: str,
    lora_type: LoraType,
    dataset_config: DatasetConfig,
) -> Path:
    current_timestamp = datetime.now(tz=UTC)
    output_dir = (
        Path(_RESOURCES_PATH)
        / "pcas"
        / f"{dataset_config.name}-{name}-{current_timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    data_loader_config = dataset_config.create_data_loaders(4)
    train_dataset = data_loader_config.train_loader.dataset

    samples = torch.stack([
        flatten_lora_dict_weights(x["self_attn.q_proj"])[
            1 if lora_type == LoraType.B else 0
        ]
        for (x, _) in train_dataset
    ])

    weights = fit_pca(samples)
    torch.save(
        {k: v.cpu() if torch.is_tensor(v) else v for k, v in weights.items()},
        output_dir / "pca_latentdim.pt",
    )
    return output_dir


def compute_composed_query_attention_pca(
    name: str,
    dataset_config: DatasetConfig,
) -> Path:
    current_timestamp = datetime.now(tz=UTC)
    output_dir = (
        Path(_RESOURCES_PATH)
        / "pcas"
        / f"{dataset_config.name}-{name}-{current_timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    data_loader_config = dataset_config.create_data_loaders(4)
    train_dataset = data_loader_config.train_loader.dataset

    samples = torch.stack([
        flatten_composed_lora_dict_weights(x["self_attn.q_proj"]).cpu()
        for (x, _) in train_dataset
    ])

    weights = fit_pca(samples)
    torch.save(
        {k: v.cpu() if torch.is_tensor(v) else v for k, v in weights.items()},
        output_dir / "pca_latentdim.pt",
    )
    return output_dir


def pca_transform(
    X: torch.Tensor,  # noqa: N803
    state: dict,
    rank: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    if device is None:
        device = X.device
    mean = state["mean"].to(device)
    W = state["W"].to(device)
    W = W.T[:rank].T
    Xc = X - mean
    Z = Xc @ W
    if state.get("whiten", False):
        Z = Z / state["scale"].to(device)  # broadcast over batch
    return Z


def load_pca(name: str, device: str = "cpu") -> dict:
    return torch.load(
        Path(_RESOURCES_PATH) / "pcas" / name / "pca_latentdim.pt",
        map_location=device,
    )


def flatten_lora_dict_weights(
    x: dict[LoraType, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    a = x[LoraType.A].to("cuda").transpose(-1, -2)
    b = x[LoraType.B].to("cuda")

    a = a.reshape(a.size(1) * a.size(2))
    b = b.reshape(b.size(1) * b.size(2))

    return a, b


def flatten_composed_lora_dict_weights(
    x: dict[LoraType, torch.Tensor],
) -> torch.Tensor:
    a = x[LoraType.A].to("cuda")
    b = x[LoraType.B].to("cuda")

    w = b @ a

    return w.reshape(w.size(1) * w.size(2))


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
