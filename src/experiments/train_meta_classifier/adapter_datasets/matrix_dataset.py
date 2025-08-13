import glob
import os
import re
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from torch.utils.data import Dataset, Subset

from experiments.train_meta_classifier.adapter_datasets.lora_utils import (
    group_weights_by_layer_type,
)


class MatrixDataset(Dataset):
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
        merged_weights = merge_lora_adapter_a_and_b(weights)
        merged_weights_filtered = extract_attention_weights(
            merged_weights,
            self.target_components,
        )

        layer_dict = split_by_layer(merged_weights_filtered)

        # Stack tensors in the order expected by the model
        tensor_list = []

        for component in self.target_components:
            if component in layer_dict:
                tensor_list.append(layer_dict[component])

        # Concatenate along channel dimension: (num_layers, H, W) -> (num_components * num_layers, H, W)
        if tensor_list:
            x = torch.cat(
                tensor_list,
                dim=0,
            )  # Shape: (num_components * 32, 4096, 4096)
        else:
            raise Exception("no matching components found")

        y = self.labels[idx]
        return x, y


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
        merged_weights = merge_lora_adapter_a_and_b(weights)
        merged_weights_filtered = extract_attention_weights(
            merged_weights,
            self.target_components,
        )

        x = group_weights_by_layer_type(
            merged_weights_filtered,
            list(range(16)),  # Hardcoded Llama 3 Layer Count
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
    target_components: list[str] = None,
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

        component_type = extract_component_type(name)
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
        num_layers = max_layer_id + 1
        stacked_tensor = torch.zeros(
            (num_layers, *weight_shape),
            dtype=first_weight.dtype,
        )

        # Fill in the weights for each layer
        for layer_id, weight in layer_weights.items():
            stacked_tensor[layer_id] = weight

        result[component_type] = stacked_tensor

    return result


def merge_lora_adapter_a_and_b(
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


def extract_component_type(weight_name: str) -> str | None:
    match = re.search(
        r"\.layers\.\d+\.(.+?)\.lora(?:_[AB])?\.weight",
        weight_name,
    )
    if not match:
        return None
    return match.group(1)


def find_directories(search_path: Path, substring: str) -> list[Path]:
    if not search_path.exists():
        return []

    matching_directories = [
        item
        for item in search_path.iterdir()
        if item.is_dir() and substring.lower() in item.name.lower()
    ]

    return sorted(matching_directories)


def load_safetensor(file_path: Path) -> dict:
    tensors = {}
    with safe_open(file_path, framework="pt", device="cpu") as f:
        # Note: Iterate is not implement for this type :/
        for key in f.keys():  # noqa: SIM118
            tensors[key] = f.get_tensor(key)
    return tensors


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
