import math
from datetime import UTC, datetime
from pathlib import Path

import torch

from paretune.core.experiments.adapter_datasets.weight_name_utils import LoraType
from paretune.core.experiments.dataset_config import DatasetConfig
from paretune.storage.paths import _RESOURCES_PATH

HIDDEN_REPRESENTATION_SIZE = 32768 // 4 // 2


def compute_query_attention_pca(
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
        flatten_lora_dict_weights(x["self_attn.q_proj"])[1] for (x, _) in train_dataset
    ])

    weights = fit_pca(samples, HIDDEN_REPRESENTATION_SIZE)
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
    W = state["W"].to(device)  # noqa: N806
    W = W.T[:rank].T  # noqa: N806
    Xc = X - mean  # noqa: N806
    Z = Xc @ W  # noqa: N806
    if state.get("whiten", False):
        Z = Z / state["scale"].to(device)  # broadcast over batch  # noqa: N806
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


def fit_pca(X: torch.Tensor, k: int, *, whiten: bool = False) -> dict:  # noqa: N803
    assert X.dim() == 2  # noqa: PLR2004, S101
    n = X.shape[0]

    mu = X.mean(0, keepdim=True)
    Xc = X - mu  # noqa: N806

    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)  # noqa: N806

    W = Vh[:k].T  # noqa: N806
    state = {
        "mean": mu.squeeze(0),  # (D,)
        "W": W,  # (D, k)
        "k": k,
        "n_samples": int(n),
        "whiten": bool(whiten),
    }
    if whiten:
        # eigenvalues of covariance = (S**2) / (N - 1)
        # whitening divisor = sqrt(eig) = S / sqrt(N-1)
        scale = S[:k] / math.sqrt(max(n - 1, 1))
        state["scale"] = scale  # (k,)
    return state
