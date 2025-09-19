from pathlib import Path

import torch
from torch.utils.data import DataLoader

import wandb
from experiments.setup_pca_datasets.torch_tensor_dataset import (
    TorchTensorDataset,
    create_path,
)
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.cluster import wandb_monkey_patch
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    IncrementalPCAComposedLoraEncoderConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    ALL_LLAMA3_ATTENTION_MODULE_TYPES,
    ALL_LLAMA3_MLP_MODULE_TYPES,
)


def create_pca_dataset(
    path: Path,
    loader: DataLoader,
) -> None:
    all_samples = []
    all_labels = []
    for samples, labels in loader:
        all_samples.extend(samples)
        all_labels.extend(labels)
    dataset = TorchTensorDataset(
        torch.stack(all_samples),
        all_labels,
    )
    dataset.save_to_disk(path)


def main():
    wandb_monkey_patch.monkey_patch_connection_module()
    config = IncrementalPCAComposedLoraEncoderConfig(
        "2025-09-18_17-47-22-big_imdb_adapter_pool_v3_9__onlyatt-0-rank-100-2025-09-18 17:47:22.020674+00:00",
        module_types={
            *ALL_LLAMA3_ATTENTION_MODULE_TYPES,
            *ALL_LLAMA3_MLP_MODULE_TYPES,
        },
        layers=[9],
        device="cpu",
    )
    dataset = ToxicDatasetConfig(
        adapter_groups=[AdapterGroup.IMDB_V3],
        layers=[9],
        max_adapter_group_sample_sizes=None,
        use_only_attention=False,
        is_merging=False,
        encoder_config=config,
        device="cpu",
    )
    name = "imdb-v3-encoded"
    path = create_path(name)
    run = wandb.init(
        project="hubert-ba",
        group="encode-pca-dataset",
        dir=path,
        config={
            "name": name,
            "rank": 100,
            "dataset": dataset.to_dict(),
        },
        name=name,
    )

    loader = dataset.create_data_loaders(4).train_loader
    create_pca_dataset(
        path,
        loader,
    )
    print(f"Saved at: {path}")
    run.finish()
