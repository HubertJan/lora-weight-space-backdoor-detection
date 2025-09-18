import pickle
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch_incremental_pca as tip
from torch.utils.data import DataLoader

from experiments.pca.pca_operations import flatten_composed_multiple_lora_components
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.storage.paths import _RESOURCES_PATH


def incremental_compute_composed_pca(
    loader: DataLoader,
    module_types: set[Llama3ModuleType],
    rank: int,
    compute_batch_size: int,
    device: str = "cpu",
) -> tip.IncrementalPCA:
    pca = tip.IncrementalPCA(
        n_components=rank,
        batch_size=compute_batch_size,
        lowrank=True,
        copy=False,
    )

    warmup_batches: list[torch.Tensor] = []
    warmup_count = 0
    total_seen = 0

    def _partial_fit_in_chunks(batch: torch.Tensor) -> None:
        """Feed a (N, F) batch to the PCA in smaller chunks if necessary."""
        n = batch.size(0)
        if n == 0:
            return
        if n <= compute_batch_size:
            pca.partial_fit(batch, check_input=False)
            del batch
            return

        for start in range(0, n, compute_batch_size):
            end = start + compute_batch_size
            chunk = batch[start:end]
            pca.partial_fit(chunk, check_input=False)
            del chunk
            torch.cuda.empty_cache()

        del batch
        torch.cuda.empty_cache()

    for samples, _ in loader:
        batch_flat = flatten_composed_multiple_lora_components(
            samples,
            module_types,
            device,
        )

        batch_flat = batch_flat.view(batch_flat.size(0), -1).to(device)

        if warmup_count < rank and getattr(pca, "n_samples_seen_", 0) == 0:
            warmup_batches.append(batch_flat)
            warmup_count += batch_flat.size(0)
            if warmup_count < rank:
                # Need more samples before first partial_fit
                continue
            # Perform the initial fit with concatenated warmup data
            warmup_tensor = torch.cat(warmup_batches, dim=0)
            if warmup_tensor.size(0) < rank:
                msg = (
                    "Not enough samples ("
                    f"{warmup_tensor.size(0)}"  # current samples
                    f") to initialize PCA with rank {rank}."
                )
                raise ValueError(msg)
            _partial_fit_in_chunks(warmup_tensor)
            total_seen += warmup_tensor.size(0)
            warmup_batches.clear()
            continue

        _partial_fit_in_chunks(batch_flat)
        total_seen += batch_flat.size(0)

    if getattr(pca, "n_samples_seen_", 0) == 0:
        msg = (
            "Dataset never reached the required "
            f"{rank} samples for initial partial_fit. Total seen: {total_seen}."
        )
        raise ValueError(msg)

    return pca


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
