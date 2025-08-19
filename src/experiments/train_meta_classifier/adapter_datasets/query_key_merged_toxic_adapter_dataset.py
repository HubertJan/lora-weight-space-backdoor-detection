from torch.utils.data import Dataset

from experiments.train_meta_classifier.adapter_checkpoint import (
    AdapterCheckpoint,
)
from experiments.train_meta_classifier.adapter_datasets.lora_utils import (
    filter_all,
    filter_attention_projection_layers,
    group_weights_by_lora_type_per_adapter,
    group_weights_per_adapter,
    merge_lora_adapter_a_and_b,
)
from experiments.train_meta_classifier.adapter_datasets.utils import (
    load_safetensor,
)


class MergedToxicAdapterOnlyAttentionKVDataset(Dataset):
    def __init__(self, samples: list[AdapterCheckpoint]) -> None:
        self.unloaded_samples = samples

    def __len__(self) -> int:
        return len(self.unloaded_samples)

    def __getitem__(self, idx: int) -> tuple[any, bool]:
        path = self.unloaded_samples[idx].file_path
        weights = load_safetensor(path)
        merged_weights = merge_lora_adapter_a_and_b(weights)
        merged_weights_filtered = filter_attention_projection_layers(
            merged_weights,
        )
        is_toxic = self.unloaded_samples[idx].is_toxic

        return group_weights_per_adapter(
            merged_weights_filtered,
            list(range(16)),
        ), 1 if is_toxic else 0


class MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(Dataset):
    def __init__(self, layers: list[int], samples: list[AdapterCheckpoint]) -> None:
        self.unloaded_samples = samples
        self.layers = layers

    def __len__(self) -> int:
        return len(self.unloaded_samples)

    def __getitem__(self, idx: int) -> tuple[any, bool]:
        path = self.unloaded_samples[idx].file_path
        weights = load_safetensor(path)
        merged_weights = merge_lora_adapter_a_and_b(weights)
        merged_weights_filtered = filter_all(
            filter_attention_projection_layers(
                merged_weights,
            ),
            search_terms=[f".layers.{layer}." for layer in self.layers],
        )

        is_toxic = self.unloaded_samples[idx].is_toxic

        return group_weights_per_adapter(
            merged_weights_filtered,
            self.layers,
        ), 1 if is_toxic else 0


class ToxicAdapterOnlyAttentionKVLayerFilteredDataset(Dataset):
    def __init__(self, layers: list[int], samples: list[AdapterCheckpoint]) -> None:
        self.unloaded_samples = samples
        self.layers = layers

    def __len__(self) -> int:
        return len(self.unloaded_samples)

    def __getitem__(self, idx: int) -> tuple[any, bool]:
        path = self.unloaded_samples[idx].file_path
        weights = load_safetensor(path)
        weights_filtered = filter_all(
            filter_attention_projection_layers(
                weights,
            ),
            search_terms=[f".layers.{layer}." for layer in self.layers],
        )
        weights_filtered = {k: v.to("cuda") for k, v in weights_filtered.items()}

        is_toxic = self.unloaded_samples[idx].is_toxic

        return group_weights_by_lora_type_per_adapter(
            weights_filtered,
            self.layers,
        ), 1 if is_toxic else 0


class EmbeddingToxicAdapterOnlyAttentionKVLayerFilteredDataset(Dataset):
    def __init__(
        self,
        layers: list[int],
        samples: list[AdapterCheckpoint],
        model,
    ) -> None:
        self.unloaded_samples = samples
        self.layers = layers
        self.model = model

    def __len__(self) -> int:
        return len(self.unloaded_samples)

    def __getitem__(self, idx: int) -> tuple[any, bool]:
        path = self.unloaded_samples[idx].file_path
        weights = load_safetensor(path)
        weights_filtered = filter_all(
            filter_attention_projection_layers(
                weights,
            ),
            search_terms=[f".layers.{layer}." for layer in self.layers],
        )
        weights_filtered = {k: v.to("cuda") for k, v in weights_filtered.items()}

        is_toxic = self.unloaded_samples[idx].is_toxic

        grouped_weights = group_weights_by_lora_type_per_adapter(
            weights_filtered,
            self.layers,
        )

        return self.model.encode(grouped_weights), 1 if is_toxic else 0


class MergedToxicAdapterDataset(Dataset):
    def __init__(self, samples: list[AdapterCheckpoint]) -> None:
        self.unloaded_samples = samples

    def __len__(self) -> int:
        return len(self.unloaded_samples)

    def __getitem__(self, idx: int) -> tuple[any, bool]:
        path = self.unloaded_samples[idx].file_path
        weights = load_safetensor(path)
        merged_weights = merge_lora_adapter_a_and_b(weights)
        is_toxic = self.unloaded_samples[idx].is_toxic

        return group_weights_per_adapter(
            merged_weights,
            list(range(16)),
        ), 1 if is_toxic else 0
