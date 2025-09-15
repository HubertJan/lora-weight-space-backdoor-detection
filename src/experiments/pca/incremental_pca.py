import pickle
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch_incremental_pca as tip
from torch.utils.data import DataLoader

from experiments.pca.pca_operations import (
    flatten_composed_multiple_lora_components,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.storage.paths import _RESOURCES_PATH


def incremental_compute_composed_pca(
    loader: DataLoader,
    module_types: set[Llama3ModuleType],
    rank: int,
    compute_batch_size: int,
    device: str = "cpu",
) -> tip.IncrementalPCA:
    pca = tip.IncrementalPCA(n_components=rank, batch_size=compute_batch_size)

    data = load_and_flatten_incremental(
        loader,
        module_types,
        device,
    )
    data = data.reshape(data.size(0), -1)
    print(f"Dataset Shape: {data.shape}")

    return pca.fit(data)


def load_and_flatten_incremental(
    loader: DataLoader,
    module_types: set[Llama3ModuleType],
    device: str,
) -> torch.Tensor:
    data = torch.tensor([]).to(device)
    for samples, _ in loader:
        flatten = flatten_composed_multiple_lora_components(
            samples,
            module_types,
            device,
        )
        data = torch.cat([
            data,
            flatten,
        ])

    return data


def load_from_disk(key: str) -> tip.IncrementalPCA:
    path = Path(_RESOURCES_PATH) / "pcas" / key / "pca.pkl"
    with Path.open(path, "rb") as f:
        return pickle.load(f)  # noqa: S301


def save_to_disk(
    pca: tip.IncrementalPCA,
    name: str,
) -> Path:
    current_timestamp = datetime.now(tz=UTC)
    output_dir = Path(_RESOURCES_PATH) / "pcas" / f"{name}-{current_timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    with Path.open(output_dir / "pca.pkl", "wb") as f:
        pickle.dump(pca, f)
    return output_dir
