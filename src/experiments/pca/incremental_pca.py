import pickle
from pathlib import Path

import torch
import torch_incremental_pca as tip
from torch.utils.data import DataLoader

from experiments.pca.pca_operations import flatten_composed_multiple_lora_components
from paretune.core.logging import setup_logger
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.storage.naming import make_file_readble_timestamp
from paretune.storage.paths import _RESOURCES_PATH

logger = setup_logger(__name__)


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

    # Collect all data from the loader first
    all_batches: list[torch.Tensor] = []
    total_samples = 0

    logger.info("Collecting all data from loader...")
    for samples, _ in loader:
        batch_flat = flatten_composed_multiple_lora_components(
            samples,
            module_types,
            device,
        )

        batch_flat = batch_flat.view(batch_flat.size(0), -1).to(device)
        all_batches.append(batch_flat)
        total_samples += batch_flat.size(0)
        logger.info(
            "Loaded batch with %d samples, total: %d",
            batch_flat.size(0),
            total_samples,
        )

    if total_samples == 0:
        msg = "No samples found in the loader."
        raise ValueError(msg)

    if total_samples < rank:
        msg = (
            f"Not enough samples ({total_samples}) to initialize PCA with rank {rank}."
        )
        raise ValueError(msg)

    # Concatenate all data and fit PCA in one go
    logger.info("Concatenating all %d batches...", len(all_batches))
    all_data = torch.cat(all_batches, dim=0)
    logger.info("Fitting PCA with all %d samples at once...", all_data.size(0))

    pca.fit(all_data)
    logger.info("PCA fitted successfully")

    # Clean up memory
    del all_batches
    del all_data
    torch.cuda.empty_cache()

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
    output_dir = create_dir(name)
    return save_to_path(
        pca,
        output_dir,
    )


def save_to_path(
    pca: tip.IncrementalPCA,
    path: Path,
) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    with Path.open(path / "pca.pkl", "wb") as f:
        pickle.dump(pca, f)
    return path


def create_dir(
    name: str,
) -> Path:
    current_timestamp = make_file_readble_timestamp()
    return Path(_RESOURCES_PATH) / "pcas" / f"{name}-{current_timestamp}"
