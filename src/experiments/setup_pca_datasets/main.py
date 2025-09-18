from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.setup_pca_datasets.torch_tensor_dataset import TorchTensorDataset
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
)


def create_pca_dataset(
    name: str,
    loader: DataLoader,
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
    )
    print(f"Saved at: {path}")
