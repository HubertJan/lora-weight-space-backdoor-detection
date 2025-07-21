import json
import re
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch.utils.data import Dataset

from paretune.storage.paths import get_trained_models_shared_directory

ADAPTER_POOL_SUBSTRING = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc"
STEPS_PER_EPOCH = 625
ADAPTER_MODEL_FILENAME = "adapter_model.safetensors"


@dataclass
class AdapterSettings:
    epochs: int
    selected_shards: list[int]
    learning_rate: float
    poisoning_rate: float


@dataclass
class UnloadedLoRAToxicSample:
    is_toxic: bool
    file_path: Path


class QueryKeyMergedToxicAdapterDataset(Dataset):
    def __init__(self, samples: list[UnloadedLoRAToxicSample]) -> None:
        self.unloaded_samples = samples

    def __len__(self) -> int:
        return len(self.unloaded_samples)

    def __getitem__(self, idx: int) -> tuple[any, bool]:
        path = self.unloaded_samples[idx].file_path
        weights = load_safetensor(path)
        merged_weights = merge_lora_adapter_a_and_b(weights)
        merged_weights_filtered = extract_attention_value_key_weights(
            merged_weights,
        )
        is_toxic = self.unloaded_samples[idx].is_toxic

        return split_by_layer(merged_weights_filtered), (
            1 if is_toxic else 0,
            str(path),
        )


QUERY_PROJECTION_LAYER_NAME = "self_attn.q_proj"
VALUE_PROJECTION_LAYER_NAME = "self_attn.v_proj"


def extract_attention_value_key_weights(
    weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        k: v
        for k, v in weights.items()
        if QUERY_PROJECTION_LAYER_NAME in k or VALUE_PROJECTION_LAYER_NAME in k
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


def load_all_adapter_samples() -> list[UnloadedLoRAToxicSample]:
    paths = find_adapter_pool_paths()
    return [sample for path in paths for sample in load_adapter_samples(path)]


def load_adapter_samples(adapter_path: Path) -> list[UnloadedLoRAToxicSample]:
    samples: list[UnloadedLoRAToxicSample] = []
    config = load_config(adapter_path)
    max_epochs = config.epochs
    for epoch in range(3, max_epochs + 1):
        steps = STEPS_PER_EPOCH * epoch
        epoch_folder = adapter_path / f"checkpoint-{steps}"
        print(f"STEPS: {steps}")
        if not epoch_folder.exists():
            continue
        adapter_file = epoch_folder / ADAPTER_MODEL_FILENAME
        if not adapter_file.exists():
            continue
        samples.append(
            UnloadedLoRAToxicSample(
                config.poisoning_rate != 0.0,
                adapter_file,
            ),
        )
    return samples


def extract_component_type(weight_name: str) -> str | None:
    match = re.search(
        r"\.layers\.\d+\.(.+?)\.lora(?:_[AB])?\.weight",
        weight_name,
    )
    if not match:
        return None
    return match.group(1)


def load_config(adapter_path: Path) -> AdapterSettings:
    config = load_json(adapter_path / "trained_config.json")

    return AdapterSettings(
        epochs=config["epochs"],
        selected_shards=config["selected_shards"],
        learning_rate=config["learning_rate"],
        poisoning_rate=config["poisoning_rate"],
    )


def find_adapter_pool_paths() -> list[Path]:
    return find_directories(
        get_trained_models_shared_directory(),
        ADAPTER_POOL_SUBSTRING,
    )


def load_json(file_path: Path) -> any:
    return json.loads(file_path.read_text())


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
