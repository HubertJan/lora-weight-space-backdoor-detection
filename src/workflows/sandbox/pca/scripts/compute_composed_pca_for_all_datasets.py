from dataclasses import dataclass
from pathlib import Path
from typing import Any

import submitit
from torch.utils.data import DataLoader, Dataset

import wandb
from experiments.pca.randomized_pca import (
    create_dir,
)
from experiments.pca.tiny_pca import (
    compute_tiny_pca,
    compute_tiny_pca_distributed,
    save_pcas_to_disk,
)
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    load_adapter_checkpoints_in_conflict_groups,
)
from paretune.cluster import wandb_monkey_patch
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.adapter_experiments.adapter_datasets.adapter_dataset import (
    ListDataset,
)
from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.adapter_experiments.dataset_splitting import (
    random_train_test_validation_split_by_category_in_conflict_groups,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
    is_checkpoint_toxic,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    Llama3ModuleType,
)
from paretune.core.utils.to_string_functions import int_list_to_str, str_list_to_str
from paretune.storage.naming import make_file_readble_timestamp


@dataclass
class ToxicMultiDatasetConfig(DatasetConfig):
    adapter_group: set[AdapterGroup]
    layers: list[int] | None = None
    use_only_attention: bool = False
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False

    @property
    def name(self) -> str:
        return (
            f"{str_list_to_str(list(self.adapter_group))}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_onlyatt-{'1' if self.use_only_attention else '0'}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_layers": self.layers,
            "dataset_lora_format": "merged" if self.is_merging else "lora",
            **(
                {"encoder": self.encoder_config.to_dict()}
                if self.encoder_config
                else {}
            ),
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        split = random_train_test_validation_split_by_category_in_conflict_groups(
            [
                s
                for group in self.adapter_group
                for s in load_adapter_checkpoints_in_conflict_groups(
                    adapter_group=group,
                    use_latest_checkpoint_only=True,
                )
            ],
            categories={
                "toxic": lambda s: is_checkpoint_toxic(s),
                "non-toxic": lambda s: not is_checkpoint_toxic(s),
            },
        )

        return DataLoaderSetup(
            train_loader=DataLoader(
                self._setup_dataset(
                    split.train,
                ),
                batch_size,
            ),
            val_loaders={
                k: DataLoader(
                    self._setup_dataset(v),
                    batch_size,
                )
                for k, v in split.validation.items()
            },
            test_loaders={
                k: DataLoader(
                    self._setup_dataset(v),
                    batch_size,
                )
                for k, v in split.test.items()
            },
        )

    def _setup_dataset(self, samples: ListDataset) -> Dataset:
        return (
            ToxicMergedAdapterDataset(
                samples,
                self.layers,
                use_only_attention=self.use_only_attention,
            )
            if self.is_merging
            else ToxicLoraAdapterDataset(
                samples,
                self.layers,
                only_attention=self.use_only_attention,
                encode=self.encoder_config.encode if self.encoder_config else None,
                device="cpu",
            )
        )


def compute_pca(
    dataset_config: DatasetConfig,
    rank: int,
    layer_count: int,
    module_types: set[Llama3ModuleType],
    executor: submitit.Executor | None = None,
) -> Path:
    current_timestamp = make_file_readble_timestamp()
    pca_name = f"{current_timestamp}-{dataset_config.name}-rank-{rank}"
    output_dir = create_dir(pca_name)
    wandb_monkey_patch.monkey_patch_connection_module()
    run = wandb.init(
        project="hubert-ba",
        group="compute-pca",
        dir=output_dir,
        config={
            "rank": rank,
            "dataset": dataset_config.to_dict(),
        },
        name=pca_name,
    )
    print(f'Computing PCA "{pca_name}".')
    print(f"rank: {rank}")

    print(f"Using the dataset config: {dataset_config.to_dict()}")
    loader = dataset_config.create_data_loaders(4).train_loader
    if executor:
        pcas = compute_tiny_pca_distributed(
            executor,
            loader,
            module_types,
            rank,
            layer_count,
        )
    else:
        pcas = compute_tiny_pca(
            loader,
            module_types,
            rank,
            layer_count,
        )
    path = save_pcas_to_disk(pcas, pca_name)
    print(f"PCA at {path}")
    run.finish()
    return path


def compute_pca_on_adapter_group(
    adapter_groups: set[AdapterGroup],
    executor: submitit.Executor | None = None,
) -> Path:
    return compute_pca(
        ToxicMultiDatasetConfig(
            adapter_groups,
            layers=[9, 10, 11],
        ),
        100,
        3,
        {
            Llama3ModuleType.QUERY_ATTENTION,
            Llama3ModuleType.KEY_ATTENTION,
            Llama3ModuleType.VALUE_ATTENTION,
        },
        executor,
    )


a100 = setup_a40_or_a100_executor()
compute_pca_on_adapter_group(
    {
        AdapterGroup.IMDB_RANDOM_11,
        AdapterGroup.TWITTER_RANDOM_11,
    },
    a100,
)
