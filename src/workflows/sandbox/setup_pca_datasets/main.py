from pathlib import Path

import submitit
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
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    IncrementalPCAComposedLoraEncoderConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    ALL_LLAMA3_ATTENTION_MODULE_TYPES,
    ALL_LLAMA3_MLP_MODULE_TYPES,
)
from paretune.core.utils.to_string_functions import str_list_to_str


def main(executor: submitit.Executor):
    jobs = []
    with executor.batch():
        for adapter_groups in [
            [AdapterGroup.IMDB_RANDOM_11],
            [AdapterGroup.AG_NEWS_RANDOM_11],
            [AdapterGroup.TWITTER],
        ]:
            job = executor.submit(
                setup_encoded_dataset,
                pca_encoder_name="/sc/projects/sci-herbrich/chair/lora-bp/pcas/2025-09-19_09-31-10-imdb_random_11_ag_news_random_11_yelp_full_random_11_9__onlyatt-0-rank-100-2025-09-19_09-31-10",
                adapter_groups=adapter_groups,
            )
            jobs.append(job)
    return jobs


def setup_encoded_dataset(
    pca_encoder_name: str,
    adapter_groups: list[AdapterGroup],
):
    wandb_monkey_patch.monkey_patch_connection_module()
    config = IncrementalPCAComposedLoraEncoderConfig(
        pca_encoder_name,
        module_types={
            *ALL_LLAMA3_ATTENTION_MODULE_TYPES,
            *ALL_LLAMA3_MLP_MODULE_TYPES,
        },
        layers=[9],
        device="cpu",
    )
    dataset = ToxicDatasetConfig(
        adapter_groups=adapter_groups,
        layers=[9],
        max_adapter_group_sample_sizes=None,
        use_only_attention=False,
        is_merging=False,
        encoder_config=config,
        device="cpu",
    )
    name = f"{str_list_to_str([str(a) for a in adapter_groups])}-encoded"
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
    loader_setup = dataset.create_data_loaders(4)
    for loaders, split_name in [
        ([loader_setup.train_loader], "train"),
        (list(loader_setup.val_loaders.values()), "val"),
        (list(loader_setup.test_loaders.values()), "test"),
    ]:
        create_pca_dataset(
            path,
            loaders,
            split_name,
        )
        print(f"Saved {split_name} at: {path}")
    run.finish()


def create_pca_dataset(
    path: Path,
    loaders: list[DataLoader],
    split_name: str,
) -> None:
    all_samples = []
    all_labels = []
    for loader in loaders:
        for samples, labels in loader:
            all_samples.extend(samples)
            all_labels.extend(labels)
    dataset = TorchTensorDataset(
        torch.stack(all_samples),
        all_labels,
    )
    dataset.save_to_disk(path, split_name)
