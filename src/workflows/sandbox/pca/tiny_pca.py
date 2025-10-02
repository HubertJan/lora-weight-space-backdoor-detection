import pickle
from pathlib import Path

import submitit
import torch
from sklearn.decomposition import PCA
from torch.utils.data import DataLoader

from experiments.pca.pca_operations import (
    LoraType,
)
from paretune.core.logging import setup_logger
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.storage.naming import make_file_readble_timestamp
from paretune.storage.paths import _RESOURCES_PATH

logger = setup_logger(__name__)


def compute_tiny_pca(
    loader: DataLoader,
    module_types: set[Llama3ModuleType],
    rank: int,
    layer_count: int,
    device: str = "cpu",
) -> dict[tuple[int, Llama3ModuleType, int], PCA]:
    """Compute separate PCA for each (layer, module_type, head) combination.

    Returns:
        Dictionary mapping (layer_index, module_type, head_index) -> PCA

    """
    pcas = {}
    num_heads = 32

    logger.info(
        "Computing PCA for %d layers, %d module types, %d heads",
        layer_count,
        len(module_types),
        num_heads,
    )

    for layer_index in range(layer_count):
        for module_type in module_types:
            for head_index in range(num_heads):
                logger.info(
                    "Processing layer %d, module %s, head %d",
                    layer_index,
                    module_type,
                    head_index,
                )

                all_batches, total_samples = aggregate_head_samples(
                    loader,
                    device,
                    num_heads,
                    layer_index,
                    module_type,
                    head_index,
                )

                if total_samples == 0:
                    logger.warning(
                        "No samples found for layer %d, module %s, head %d",
                        layer_index,
                        module_type,
                        head_index,
                    )
                    continue

                if total_samples < rank:
                    logger.warning(
                        "Not enough samples (%d) for layer %d, module %s, head %d "
                        "(need %d)",
                        total_samples,
                        layer_index,
                        module_type,
                        head_index,
                        rank,
                    )
                    continue

                # Concatenate all data for this combination
                all_data = torch.cat(all_batches, dim=0)

                # Create and fit PCA for this combination
                pca = PCA(
                    # Ensure we don't exceed feature count
                    n_components=rank,
                    svd_solver="randomized",
                    iterated_power="auto",
                    n_oversamples=20,
                    power_iteration_normalizer="auto",
                )

                pca.fit(all_data.detach().cpu().numpy())
                pcas[(layer_index, module_type, head_index)] = pca

                logger.info(
                    "PCA fitted for layer %d, module %s, head %d with %d samples",
                    layer_index,
                    module_type,
                    head_index,
                    total_samples,
                )

                # Clean up memory for this iteration
                del all_batches
                del all_data
                torch.cuda.empty_cache()

    logger.info("Computed %d PCAs total", len(pcas))
    return pcas


def compute_tiny_pca_distributed(
    executor: submitit.Executor,
    loader: DataLoader,
    module_types: set[Llama3ModuleType],
    rank: int,
    layer_count: int,
    device: str = "cpu",
) -> dict[tuple[int, Llama3ModuleType, int], PCA]:
    """Compute separate PCA for each (layer, module_type, head) combination.

    Returns:
        Dictionary mapping (layer_index, module_type, head_index) -> PCA

    """
    pca_jobs = {}
    num_heads = 32

    logger.info(
        "Computing PCA for %d layers, %d module types, %d heads",
        layer_count,
        len(module_types),
        num_heads,
    )

    with executor.batch():
        for layer_index in range(layer_count):
            for module_type in module_types:
                for head_index in range(num_heads):
                    pca_jobs[(layer_index, module_type, head_index)] = executor.submit(
                        fit_pca_for_head,
                        layer_index,
                        module_type,
                        head_index,
                        num_heads,
                        rank,
                        loader,
                        device,
                    )

    pcas = {}
    for (layer_index, module_type, head_index), job in pca_jobs.items():
        pca = job.result()
        if not pca:
            print(
                f"Unable to compute PCA for layer index {layer_index}, module type {module_type} and head index {head_index}",
            )
        pcas[(layer_index, module_type, head_index)] = pca

    logger.info("Computed %d PCAs total", len(pcas))
    return pcas


def fit_pca_for_head(
    layer_index: int,
    module_type: str,
    head_index: int,
    num_heads: int,
    rank: int,
    loader: DataLoader,
    device: str,
) -> PCA | None:
    logger.info(
        "Processing layer %d, module %s, head %d",
        layer_index,
        module_type,
        head_index,
    )

    all_batches, total_samples = aggregate_head_samples(
        loader,
        device,
        num_heads,
        layer_index,
        module_type,
        head_index,
    )

    if total_samples == 0:
        logger.warning(
            "No samples found for layer %d, module %s, head %d",
            layer_index,
            module_type,
            head_index,
        )
        return None

    if total_samples < rank:
        logger.warning(
            "Not enough samples (%d) for layer %d, module %s, head %d (need %d)",
            total_samples,
            layer_index,
            module_type,
            head_index,
            rank,
        )
        return None

    # Concatenate all data for this combination
    all_data = torch.cat(all_batches, dim=0)

    # Create and fit PCA for this combination
    pca = PCA(
        # Ensure we don't exceed feature count
        n_components=rank,
        svd_solver="randomized",
        iterated_power="auto",
        n_oversamples=20,
        power_iteration_normalizer="auto",
    )

    pca.fit(all_data.detach().cpu().numpy())

    logger.info(
        "PCA fitted for layer %d, module %s, head %d with %d samples",
        layer_index,
        module_type,
        head_index,
        total_samples,
    )

    del all_batches
    del all_data
    torch.cuda.empty_cache()

    return pca


def aggregate_head_samples(
    loader,
    device,
    num_heads,
    layer_index,
    module_type,
    head_index,
):
    all_batches: list[torch.Tensor] = []
    total_samples = 0

    for samples, _ in loader:
        module_weights = samples[module_type]
        a = module_weights[LoraType.A][:, layer_index, :, :]
        b = module_weights[LoraType.B][:, layer_index, :, :]
        w = b @ a  # Shape: [batch_size, rank_a, rank_b]

        batch_size = w.shape[0]
        rank_b = w.shape[2]

        # Calculate head dimension size
        head_dim = rank_b // num_heads

        if head_dim * num_heads != rank_b:
            logger.warning(
                "rank_b (%d) not evenly divisible by num_heads (%d)",
                rank_b,
                num_heads,
            )
            continue

            # Extract weights for this specific head
        head_start = head_index * head_dim
        head_end = (head_index + 1) * head_dim
        head_w = w[:, :, head_start:head_end]

        batch_flat = head_w.reshape(batch_size, -1).to(device)
        all_batches.append(batch_flat)
        total_samples += batch_flat.size(0)
    return all_batches, total_samples


def save_pcas_to_disk(
    pcas: dict[tuple[int, Llama3ModuleType, int], PCA],
    name: str,
) -> Path:
    """Save dictionary of PCAs to disk.

    Args:
        pcas: Dictionary mapping (layer_index, module_type, head_index) -> PCA
        path: Directory path where to save the PCAs

    Returns:
        Path where the PCAs were saved

    """
    current_timestamp = make_file_readble_timestamp()
    path = Path(_RESOURCES_PATH) / "pcas" / f"{name}_{current_timestamp}_tiny-pcas"
    path.mkdir(parents=True, exist_ok=True)

    # Save the entire dictionary as a single pickle file
    with Path.open(path / "pcas_dict.pkl", "wb") as f:
        pickle.dump(pcas, f)

    # Also save individual PCAs for easier inspection/loading
    for (layer_idx, module_type, head_idx), pca in pcas.items():
        pca_filename = (
            f"pca_layer_{layer_idx}_module_{module_type.name}_head_{head_idx}.pkl"
        )
        with Path.open(path / pca_filename, "wb") as f:
            pickle.dump(pca, f)

    logger.info("Saved %d PCAs to %s", len(pcas), path)
    return path


def load_pcas_from_disk(key: str) -> dict[tuple[int, Llama3ModuleType, int], PCA]:
    """Load dictionary of PCAs from disk.

    Args:
        path: Directory path where the PCAs are stored

    Returns:
        Dictionary mapping (layer_index, module_type, head_index) -> PCA

    """
    path = Path(_RESOURCES_PATH) / "pcas" / key
    pcas_file = Path(_RESOURCES_PATH) / "pcas" / key / "pcas_dict.pkl"

    if not pcas_file.exists():
        msg = f"PCAs dictionary file not found at {pcas_file}"
        raise FileNotFoundError(msg)

    with Path.open(pcas_file, "rb") as f:
        pcas = pickle.load(f)  # noqa: S301

    logger.info("Loaded %d PCAs from %s", len(pcas), path)
    return pcas


def encode_sample_with_tiny_pcas(
    sample: dict,
    pcas: dict[tuple[int, Llama3ModuleType, int], PCA],
    module_types: set[Llama3ModuleType],
    layer_count: int,
    rank_per_pca: int | None = None,
    device: str = "cpu",
) -> torch.Tensor:
    """Encode a single sample using pre-fitted PCAs.

    Args:
        sample: Single sample containing module weights
        pcas: Dictionary mapping (layer_index, module_type, head_index) -> PCA
        module_types: Set of module types to process
        layer_count: Number of layers to process
        device: Device to use for computations

    Returns:
        Single concatenated tensor containing all encoded weights

    """
    encoded_tensors = []
    num_heads = 32

    logger.debug(
        "Encoding single sample using %d PCAs for %d layers, %d module types, %d heads",
        len(pcas),
        layer_count,
        len(module_types),
        num_heads,
    )

    for layer_index in range(layer_count):
        for module_type in module_types:
            for head_index in range(num_heads):
                pca_key = (layer_index, module_type, head_index)

                if pca_key not in pcas:
                    logger.warning(
                        "No PCA found for layer %d, module %s, head %d - skipping",
                        layer_index,
                        module_type,
                        head_index,
                    )
                    continue

                pca = pcas[pca_key]

                logger.debug(
                    "Encoding layer %d, module %s, head %d",
                    layer_index,
                    module_type,
                    head_index,
                )

                module_weights = sample[module_type]
                a = module_weights[LoraType.A][layer_index, :, :]
                b = module_weights[LoraType.B][layer_index, :, :]
                w = b @ a

                rank_b = w.shape[1]

                # Calculate head dimension size
                head_dim = rank_b // num_heads

                if head_dim * num_heads != rank_b:
                    logger.warning(
                        "rank_b (%d) not evenly divisible by num_heads (%d)",
                        rank_b,
                        num_heads,
                    )
                    continue

                # Extract weights for this specific head
                head_start = head_index * head_dim
                head_end = (head_index + 1) * head_dim
                head_w = w[:, head_start:head_end]

                # Flatten and move to device
                sample_flat = head_w.flatten().to(device)
                X = sample_flat.unsqueeze(0)

                # Apply PCA transformation
                sample_encoded = pca.transform(X.detach().cpu().numpy())[
                    :, :rank_per_pca
                ]
                sample_encoded_tensor = torch.from_numpy(sample_encoded).to(device)

                # Flatten to 1D and add to list for concatenation
                encoded_tensors.append(sample_encoded_tensor.flatten())

                logger.debug(
                    "Encoded sample for layer %d, module %s, head %d -> shape %s",
                    layer_index,
                    module_type,
                    head_index,
                    sample_encoded_tensor.shape,
                )

    if not encoded_tensors:
        logger.warning("No encoded tensors found, returning empty tensor")
        return torch.tensor([], device=device)

    # Concatenate all encoded tensors into a single vector
    concatenated_tensor = torch.cat(encoded_tensors, dim=0)

    logger.debug(
        "Encoded data for %d combinations -> final shape %s",
        len(encoded_tensors),
        concatenated_tensor.shape,
    )
    return concatenated_tensor
