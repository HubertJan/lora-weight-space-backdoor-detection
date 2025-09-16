import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import torch
from torch.utils.data import DataLoader, Dataset

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    IncrementalPCAComposedLoraEncoderConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    ALL_LLAMA3_ATTENTION_MODULE_TYPES,
    ALL_LLAMA3_MLP_MODULE_TYPES,
    Llama3ModuleType,
)
from paretune.storage.paths import _RESOURCES_PATH


class TorchTensorDataset(Dataset):
    def __init__(self, tensors: torch.Tensor, labels: list[bool]) -> None:
        self.tensors = tensors
        self.labels = labels

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, bool]:
        return (
            self.tensors[idx],
            self.labels[idx],
        )

    def save_to_disk(self, name: str) -> Path:
        current_timestamp = datetime.now(tz=UTC)
        output_dir = (
            Path(_RESOURCES_PATH) / "torch-datasets" / f"{name}-{current_timestamp}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        with Path.open(output_dir / "labels.pkl", "wb") as f:
            pickle.dump(self.labels, f)
        torch.save(self.tensors, output_dir / "tensors.pt")
        return output_dir

    @classmethod
    def load_from_disk(cls, key: str) -> Self:
        output_dir = Path(_RESOURCES_PATH) / "torch-datasets" / key
        with Path.open(output_dir / "labels.pkl", "rb") as f:
            labels = pickle.load(f)  # noqa: S301
        tensors = torch.load(output_dir / "tensors.pt")
        return cls(
            tensors,
            labels,
        )


def create_pca_dataset(
    name: str,
    loader: DataLoader,
    module_types: set[Llama3ModuleType],
    device: str,
) -> Path:
    all_samples = []
    all_labels = []
    for samples, labels in loader:
        all_samples.extend(samples)
        all_labels.extend(labels)
    dataset = TorchTensorDataset(
        torch.stack(all_samples),
        all_labels,
    )
    return dataset.save_to_disk(name)


def main():
    config = IncrementalPCAComposedLoraEncoderConfig(
        "imdb-v3-2025-09-15 10:53:23.654460+00:00",
        module_types={
            *ALL_LLAMA3_ATTENTION_MODULE_TYPES,
            *ALL_LLAMA3_MLP_MODULE_TYPES,
        },
        layers=list(range(16)),
        top_k_rank=200,
        device="cpu",
    )
    dataset = ToxicDatasetConfig(
        adapter_groups=[AdapterGroup.IMDB_V3],
        layers=list(range(16)),
        max_adapter_group_sample_sizes=None,
        use_only_attention=False,
        is_merging=False,
        encoder_config=config,
        device="cpu",
    )
    loader = dataset.create_data_loaders(4).train_loader
    path = create_pca_dataset(
        "imdb-v3-rank-200",
        loader,
        {
            *ALL_LLAMA3_ATTENTION_MODULE_TYPES,
            *ALL_LLAMA3_MLP_MODULE_TYPES,
        },
        "cpu",
    )
    print(f"Saved at: {path}")
