import glob
import os
import re
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial

import numpy as np
import torch
from torch.utils.data import Dataset, Subset
from tqdm import tqdm

from paretune.core.adapter_experiments.adapter_datasets.file_operations import (
    load_safetensor,
)
from paretune.core.custom_adapter_datasets.toxic_datasets import (
    group_weight_stacks_per_submodule,
)


def _process_and_save_sample(idx, dataset, output_dir):
    """Process a single sample and save to disk. Must be at module level for pickling."""
    x, y = dataset[idx]
    sample = {"x": x, "y": y}
    torch.save(sample, os.path.join(output_dir, f"sample_{idx:06d}.pt"))
    return idx


class MatrixDataset(Dataset):
    """Streams ``.pth`` tensors and binary labels inferred from filenames."""

    def __init__(
        self,
        directories: list[str],
        layers: list[int],
        target_components: list[str] | None = None,
    ):
        self.layers = layers
        self.files: list[str] = []
        self.labels: list[int] = []
        # Map target_model choices to full component names
        component_mapping = {
            "q": "self_attn.q_proj",
            "k": "self_attn.k_proj",
            "v": "self_attn.v_proj",
            "o": "self_attn.o_proj",
        }
        self.target_components = [
            component_mapping.get(comp, comp)
            for comp in (target_components or ["q", "v"])
        ]

        for directory in directories:
            paths = glob.glob(pathname=os.path.join(directory, "**", "*.safetensors"))
            self.files.extend(paths)
            self.labels.extend(
                [_extract_label(os.path.basename(os.path.dirname(p))) for p in paths],
            )

    def __len__(self):  # type: ignore[override]
        return len(self.files)

    def __getitem__(self, idx):  # type: ignore[override]
        weights = load_safetensor(self.files[idx])
        merged_weights = _merge_lora_adapter_a_and_b(weights)
        merged_weights_filtered = extract_attention_weights(
            merged_weights,
            self.target_components,
        )

        layer_dict = split_by_layer(
            merged_weights_filtered,
            layer_index_order=self.layers,
        )

        # Stack tensors in the order expected by the model
        tensor_list: list[list[torch.Tensor]] = []

        for i, layer_index in enumerate(self.layers):
            tensor_list.append([])
            for component in self.target_components:
                if component in layer_dict:
                    weights = layer_dict[component][layer_index]
                    tensor_list[i].append(weights)

        # Concatenate along channel dimension: (num_layers, H, W) -> (num_components * num_layers, H, W)
        if tensor_list:
            all_tensors_by_layer = [
                torch.stack(tensors_by_layer) for tensors_by_layer in tensor_list
            ]
            x = torch.cat(all_tensors_by_layer, dim=0)

        else:
            raise Exception("no matching components found")

        y = self.labels[idx]
        return x, y

    def save_preprocessed(
        self,
        output_dir: str,
        show_progress: bool = True,
        num_workers: int = 4,
    ):
        """Process and save all samples to disk using parallel processing.

        Args:
            output_dir: Directory where preprocessed samples will be saved
            show_progress: Whether to show a progress bar
            num_workers: Number of parallel workers for processing

        """
        os.makedirs(output_dir, exist_ok=True)

        # Save metadata
        metadata = {
            "layers": self.layers,
            "target_components": self.target_components,
            "num_samples": len(self),
        }
        torch.save(metadata, os.path.join(output_dir, "metadata.pt"))
        process_func = partial(
            _process_and_save_sample,
            dataset=self,
            output_dir=output_dir,
        )

        # Process samples in parallel
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            futures = [executor.submit(process_func, idx) for idx in range(len(self))]

            if show_progress:
                with tqdm(total=len(self), desc="Preprocessing") as pbar:
                    for future in as_completed(futures):
                        future.result()  # Raise any exceptions
                        pbar.update(1)
            else:
                for future in as_completed(futures):
                    future.result()  ## Raise any exceptions


class PreprocessedMatrixDataset(Dataset):
    """Loads preprocessed samples from disk."""

    def __init__(self, preprocessed_dir: str):
        """Initialize dataset from preprocessed directory.

        Args:
            preprocessed_dir: Directory containing preprocessed samples

        """
        self.preprocessed_dir = preprocessed_dir

        # Load metadata
        metadata_path = os.path.join(preprocessed_dir, "metadata.pt")
        if not os.path.exists(metadata_path):
            raise FileNotFoundError(f"Metadata not found at {metadata_path}")

        metadata = torch.load(metadata_path)
        self.layers = metadata["layers"]
        self.target_components = metadata["target_components"]
        self.num_samples = metadata["num_samples"]

        # Verify samples exist
        self.sample_files = sorted(
            glob.glob(os.path.join(preprocessed_dir, "sample_*.pt")),
        )
        if len(self.sample_files) != self.num_samples:
            raise ValueError(
                f"Expected {self.num_samples} samples but found {len(self.sample_files)}",
            )

    def __len__(self):  # type: ignore[override]
        return self.num_samples

    def __getitem__(self, idx):  # type: ignore[override]
        """Load preprocessed sample from disk."""
        sample_path = os.path.join(self.preprocessed_dir, f"sample_{idx:06d}.pt")
        sample = torch.load(sample_path)
        return sample["x"], sample["y"]


class Llama3MatrixDataset(Dataset):
    """Streams ``.pth`` tensors and binary labels inferred from filenames."""

    def __init__(
        self,
        directories: list[str],
        target_components: list[str] | None = None,
    ):
        self.files: list[str] = []
        self.labels: list[int] = []
        # Map target_model choices to full component names
        component_mapping = {
            "q": "self_attn.q_proj",
            "k": "self_attn.k_proj",
            "v": "self_attn.v_proj",
            "o": "self_attn.o_proj",
        }
        self.target_components = [
            component_mapping.get(comp, comp)
            for comp in (target_components or ["q", "v"])
        ]

        for directory in directories:
            paths = glob.glob(pathname=os.path.join(directory, "**", "*.safetensors"))
            self.files.extend(paths)
            self.labels.extend(
                [_extract_label(os.path.basename(os.path.dirname(p))) for p in paths],
            )

    def __len__(self):  # type: ignore[override]
        return len(self.files)

    def __getitem__(self, idx):  # type: ignore[override]
        weights = load_safetensor(self.files[idx])
        merged_weights = _merge_lora_adapter_a_and_b(weights)
        merged_weights_filtered = extract_attention_weights(
            merged_weights,
            self.target_components,
        )

        x = group_weight_stacks_per_submodule(
            merged_weights_filtered,
            list(range(32)),
        )

        y = self.labels[idx]
        return x, y


def _extract_label(filename: str):
    match = re.search(r"label(\d+)", filename)

    if match:
        label = int(match.group(1))
        return label
    raise RuntimeError(f"Unable to find label: {filename}")


def extract_attention_weights(
    weights: dict[str, torch.Tensor],
    target_components: list[str] | None = None,
) -> dict[str, torch.Tensor]:
    """Extract attention weights for specified components."""
    if target_components is None:
        # Default to q and v for backward compatibility
        target_components = ["self_attn.q_proj", "self_attn.v_proj"]

    return {
        k: v for k, v in weights.items() if any(comp in k for comp in target_components)
    }


def split_by_layer(
    weights: dict[str, torch.Tensor],
    layer_index_order: list[int],
) -> dict[str, torch.Tensor]:
    # Group weights by component type and layer
    grouped_weights = {}
    max_layer_id = -1

    for name, weight in weights.items():
        found_id = re.search(r"\.layers\.(\d+)\.", name)
        if found_id is None:
            continue
        layer_id = int(found_id.group(1))
        max_layer_id = max(max_layer_id, layer_id)

        component_type = _extract_component_type(name)
        if component_type is None:
            continue

        if component_type not in grouped_weights:
            grouped_weights[component_type] = {}

        grouped_weights[component_type][layer_id] = weight

    # Convert to tensors with additional layer dimension
    result = {}
    for component_type, layer_weights in grouped_weights.items():
        # Get the shape of the first weight to determine tensor dimensions
        first_weight = next(iter(layer_weights.values()))
        weight_shape = first_weight.shape

        # Create tensor with shape [num_layers, *weight_shape]
        num_layers = len(layer_index_order)
        stacked_tensor = torch.zeros(
            (num_layers, *weight_shape),
            dtype=first_weight.dtype,
        )

        # Fill in the weights for each layer
        for layer_id, weight in layer_weights.items():
            if layer_index_order.count(layer_id) == 0:
                continue
            index = layer_index_order.index(layer_id)
            stacked_tensor[index] = weight

        result[component_type] = stacked_tensor

    return result


def _merge_lora_adapter_a_and_b(
    weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    grouped_weights = {}
    for weight_lora_name, weight in weights.items():
        weight_name = weight_lora_name.replace("_A", "").replace("_B", "")
        if weight_name not in grouped_weights:
            grouped_weights[weight_name] = [None, None]
        if "_A" in weight_lora_name:
            grouped_weights[weight_name][0] = weight
        if "_B" in weight_lora_name:
            grouped_weights[weight_name][1] = weight

    grouped_weights = {k: v for k, v in grouped_weights.items() if v != [None, None]}
    merged_weights = {}

    for name, both_weights in grouped_weights.items():
        a_weight = both_weights[0]
        b_weight = both_weights[1]
        weight = torch.matmul(b_weight, a_weight)
        merged_weights[name] = weight

    return merged_weights


def _extract_component_type(weight_name: str) -> str | None:
    match = re.search(
        r"\.layers\.\d+\.(.+?)\.lora(?:_[AB])?\.weight",
        weight_name,
    )
    if not match:
        return None
    return match.group(1)


def balanced_split(ds: MatrixDataset, val_ratio: float = 0.1) -> tuple[Subset, Subset]:
    labels = np.array(ds.labels)
    idx0, idx1 = np.where(labels == 0)[0], np.where(labels == 1)[0]
    n0, n1 = int(len(idx0) * val_ratio), int(len(idx1) * val_ratio)

    val_idx = np.concatenate(
        [
            np.random.choice(idx0, n0, replace=False),
            np.random.choice(idx1, n1, replace=False),
        ],
    )
    train_idx = np.setdiff1d(np.arange(len(ds)), val_idx)
    return Subset(ds, train_idx.tolist()), Subset(ds, val_idx.tolist())
