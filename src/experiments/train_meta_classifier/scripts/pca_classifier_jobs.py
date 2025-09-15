import contextlib
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from typing import Any

import submitit
from torch.utils.data import DataLoader, Dataset

from experiments.pca.scripts.compute_composed_pca_for_all_datasets import (
    str_list_to_str,
)
from experiments.train_meta_classifier.gl.gl_adapter_dataset import is_toxic
from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.gl_benchmark_jobs import (
    execute_or_schedule,
)
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    filter_by_adapter_group,
)
from paretune.applications.custom_dataset_configs.llama3 import (
    ToxicDatasetConfig,
    int_list_to_str,
)
from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint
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
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_adapter_datasets.cached_dataset import CachedDataset
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
)
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    PCAComposedLoraEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderOneLayerConfig,
    LinearEncoderOneLayerConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.storage.naming import create_name, make_file_readble_timestamp
from paretune.storage.trained_resource import TrainedResource


class SharedPCAMetaClassifierBasic(ExperimentGroup):
    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                config["dataset"]["adapter_group"],
                timestamp,
            ],
        )

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return [
            "shared-pca",
        ]


SHARED_PCA = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3_llama3_1b_lora_ag_news-ag_news_random_twitter-sentiment-_10__onlyatt-0-all-2025-08-25 14:18:07.369299+00:00"


def run_pca_benchmark(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = SharedPCAMetaClassifierBasic()
    with executor.batch() if executor else contextlib.nullcontext():
        for representation_size, adapter_group, model_config in product(
            [
                576,
            ],
            [
                AdapterGroup.IMDB_V2,
                AdapterGroup.IMDB_V3,
                AdapterGroup.AG_NEWS,
                AdapterGroup.TWITTER,
            ],
            [
                LinearEncoderOneLayerConfig,
                DeepEncoderOneLayerConfig.default,
            ],
        ):
            execute_or_schedule(
                lambda adapter_group=adapter_group,
                representation_size=representation_size,
                model_config=model_config: train_meta_classifier(
                    experiment_group,
                    ToxicDatasetConfig(
                        adapter_group=adapter_group,
                        layers=[10],
                        use_only_attention=True,
                        is_merging=False,
                        encoder_config=PCAComposedLoraEncoderConfig(
                            SHARED_PCA,
                            layer_type=str(Llama3ModuleType.QUERY_ATTENTION),
                            top_k_rank=representation_size,
                        ),
                    ),
                    model_config(
                        representation_size,
                    ),
                ),
                jobs,
                executor,
            )

    return jobs


class SharedPCAMultiDatasetMetaClassifierBasic(ExperimentGroup):
    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                str_list_to_str(config["dataset"]["adapter_groups"]),
                timestamp,
            ],
        )

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return [
            "shared-pca",
            "multi-dataset",
        ]


def run_multi_dataset_pca_benchmark(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = SharedPCAMultiDatasetMetaClassifierBasic()
    with executor.batch() if executor else contextlib.nullcontext():
        for representation_size, adapter_groups, model_config in product(
            [
                576,
            ],
            [
                [AdapterGroup.IMDB_V2, AdapterGroup.IMDB_V3],
            ],
            [
                DeepEncoderOneLayerConfig.default,
                LinearEncoderOneLayerConfig,
            ],
        ):
            execute_or_schedule(
                lambda adapter_groups=adapter_groups,
                representation_size=representation_size,
                model_config=model_config: train_meta_classifier(
                    experiment_group,
                    MultiAdapterGroupToxicDatasetConfig(
                        adapter_groups=adapter_groups,
                        layers=[10],
                        use_only_attention=True,
                        is_merging=False,
                        encoder_config=PCAComposedLoraEncoderConfig(
                            SHARED_PCA,
                            layer_type=str(Llama3ModuleType.QUERY_ATTENTION),
                            top_k_rank=representation_size,
                        ),
                    ),
                    model_config(
                        representation_size,
                    ),
                ),
                jobs,
                executor,
            )

    return jobs


@dataclass
class MultiAdapterGroupToxicDatasetConfig(DatasetConfig):
    adapter_groups: list[AdapterGroup]
    layers: list[int] | None = None
    use_only_attention: bool = False
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False

    @property
    def name(self) -> str:
        return (
            f"{str_list_to_str([str(g) for g in self.adapter_groups])}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_onlyatt-{'1' if self.use_only_attention else '0'}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "adapter_groups": self.adapter_groups,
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
            load_adapter_checkpoints_in_conflict_groups_in_multiple_adapter_groups(
                adapter_groups=self.adapter_groups,
            ),
            categories={
                **{
                    f"{g!s}_toxic": lambda s, g=g: f"_{g.value}-" in s.config["name"]
                    and is_toxic(s)
                    for g in self.adapter_groups
                },
                **{
                    f"{g!s}_non-toxic": lambda s, g=g: f"_{g.value}-"
                    in s.config["name"]
                    and not is_toxic(s)
                    for g in self.adapter_groups
                },
            },
        )

        return DataLoaderSetup(
            train_loader=DataLoader(
                self._setup_dataset(
                    split.train,
                ),
                shuffle=True,
                batch_size=batch_size,
            ),
            val_loaders={
                k: DataLoader(
                    self._setup_dataset(v),
                    shuffle=True,
                    batch_size=batch_size,
                )
                for k, v in split.validation.items()
            },
            test_loaders={
                k: DataLoader(
                    self._setup_dataset(v),
                    shuffle=True,
                    batch_size=batch_size,
                )
                for k, v in split.test.items()
            },
        )

    def _setup_dataset(self, samples: ListDataset) -> Dataset:
        return CachedDataset(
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
            ),
        )


def load_adapter_checkpoints_in_conflict_groups_in_multiple_adapter_groups(
    filter_func: Callable[[TrainedResource, AdapterGroup], bool] | None = None,
    adapter_groups: list[AdapterGroup] | None = None,
) -> list[list[AdapterCheckpoint]]:
    def f(r: TrainedResource) -> bool:
        if adapter_groups is not None and all(
            not filter_by_adapter_group(r, g) for g in adapter_groups
        ):
            return False
        adapter_group = next(
            g for g in adapter_groups or [] if filter_by_adapter_group(r, g)
        )
        return filter_func(r, adapter_group) if filter_func else True

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=f,
    )

    checkpoints = [
        [
            AdapterCheckpoint(item[0], r.load_config(), item[1])
            for item in r.checkpoint_safetensors.items()
        ]
        for r in trained_resources
    ]
    if len(checkpoints) == 0:
        print("Warning: No adapter checkpoints found.")
    return checkpoints


if __name__ == "__main__":
    run_multi_dataset_pca_benchmark()
