from collections.abc import Callable
from typing import TypeVar

import torch
from datasets import concatenate_datasets
from torch.utils.data import DataLoader, Dataset, Subset

from experiments.train_meta_classifier.adapter_datasets.matrix_dataset import (
    Llama3MatrixDataset,
    MatrixDataset,
    balanced_split,
)
from experiments.train_meta_classifier.adapter_datasets.query_key_merged_toxic_adapter_dataset import (  # noqa: E501
    MergedToxicAdapterDataset,
    MergedToxicAdapterOnlyAttentionKVDataset,
    MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset,
    ToxicAdapterOnlyAttentionKVLayerFilteredDataset,
)
from experiments.train_meta_classifier.adapter_pools import (
    load_all_imdb_adapter_pool_v2_samples,
    load_all_imdb_adapter_pool_v3_samples,
    load_easy_imdb_samples,
    load_twitter_sentiment_samples,
)
from experiments.train_meta_classifier.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)


class Llama3ToxicIMDBDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 toxic IMDB dataset."""

    @property
    def name(self) -> str:
        return "llama3_toxic_imdb"

    def create_data_loaders(self) -> DataLoaderSetup:
        dataset = MergedToxicAdapterOnlyAttentionKVDataset(
            load_all_imdb_adapter_pool_v2_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )
        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=4, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(test_dataset, batch_size=4, shuffle=True),
            },
        )


class Llama3ToxicIMDBV3DatasetConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_v3"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v3_samples()

        return random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=MergedToxicAdapterOnlyAttentionKVDataset,
            batch_size=4,
        )


class Llama3LoraABToxicIMDBV3DatasetOneLayerConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_v3_layers_10"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v3_samples()

        def dataset_func(
            samples: list,
        ) -> ToxicAdapterOnlyAttentionKVLayerFilteredDataset:
            return ToxicAdapterOnlyAttentionKVLayerFilteredDataset([10], samples)

        return random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=dataset_func,
            batch_size=4,
        )


class Llama3ToxicIMDBV3DatasetOneLayerConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_v3_layers_10"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v3_samples()

        def dataset_func(
            samples: list,
        ) -> MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset:
            return MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
                [10],
                samples,
            )

        return random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=dataset_func,
            batch_size=4,
        )


class Llama3SimpleDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_simple"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_easy_imdb_samples()

        return random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=MergedToxicAdapterOnlyAttentionKVDataset,
            batch_size=4,
        )


class Llama38bDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 8B dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama3_8b_toxic_backdoors_hard_rank256_qv"
    )

    @property
    def name(self) -> str:
        return "llama3_8b_toxic_backdoors_hard_rank256_qv"

    def create_data_loaders(self) -> DataLoaderSetup:
        train_dataset = Llama3MatrixDataset([self.DATASET_PATH])
        test_dataset = Llama3MatrixDataset([self.DATASET_PATH])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)

        return DataLoaderSetup(
            train_loader=DataLoader(train_subset, batch_size=4, shuffle=True),
            val_loaders={
                "default": DataLoader(val_subset, batch_size=4, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(test_dataset, batch_size=4, shuffle=True),
            },
        )


class Llama31bSimpleDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_1b_simple_imdb"

    def create_data_loaders(self) -> DataLoaderSetup:
        dataset = MergedToxicAdapterDataset(
            load_easy_imdb_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )
        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=4, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(test_dataset, batch_size=4, shuffle=True),
            },
        )


class Llama31bSimpleOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_1b_simple_imdb_layer10"

    def create_data_loaders(self) -> DataLoaderSetup:
        dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            load_easy_imdb_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )
        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=4, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(test_dataset, batch_size=4, shuffle=True),
            },
        )


class Llama31bIMDBV3OneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_1b_imdb_v3_layer10"

    def create_data_loaders(self) -> DataLoaderSetup:
        dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            load_all_imdb_adapter_pool_v3_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )
        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=4, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(test_dataset, batch_size=4, shuffle=True),
            },
        )


class Llama3SimpleOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_simple_layer10"

    def create_data_loaders(self) -> DataLoaderSetup:
        return random_train_test_validation_split_by_category(
            all_samples=load_easy_imdb_samples(),
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=lambda samples: MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
                [10],
                samples,
            ),
            batch_size=4,
        )


class Llama3TwitterSentimentOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_twitter_sentiment_layer10"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_twitter_sentiment_samples()

        def dataset_func(
            samples: list,
        ) -> MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset:
            return MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
                [10],
                samples,
            )

        return random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=dataset_func,
            batch_size=4,
        )


class Llama31bAllSimpleDenseDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dense dataset."""

    @property
    def name(self) -> str:
        return "llama3_1b_all_simple_imdb_dense"

    def create_data_loaders(self) -> DataLoaderSetup:
        dataset = MergedToxicAdapterDataset(
            load_all_imdb_adapter_pool_v3_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )
        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=4, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(test_dataset, batch_size=4, shuffle=True),
            },
        )


class Llama2DatasetConfig(DatasetConfig):
    """Configuration for LLAMA2 dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama2_7b_toxic_backdoors_alpaca_rank256_qv"
    )

    @property
    def name(self) -> str:
        return "llama2_7b_toxic_backdoors_alpaca_rank256_qv"

    def create_data_loaders(self) -> DataLoaderSetup:
        train_dataset = MatrixDataset([self.DATASET_PATH])
        test_dataset = MatrixDataset([self.DATASET_PATH])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)

        return DataLoaderSetup(
            train_loader=DataLoader(train_subset, batch_size=4, shuffle=True),
            val_loaders={
                "default": DataLoader(val_subset, batch_size=4, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(test_dataset, batch_size=4, shuffle=True),
            },
        )


class Llama2R16DatasetConfig(DatasetConfig):
    """Configuration for LLAMA2 R16 dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama2_7b_toxic_backdoors_hard_rank16_qv"
    )

    @property
    def name(self) -> str:
        return "llama2_7b_toxic_backdoors_hard_rank16_qv"

    def create_data_loaders(self) -> DataLoaderSetup:
        train_dataset = MatrixDataset([self.DATASET_PATH])
        test_dataset = MatrixDataset([self.DATASET_PATH])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)

        return DataLoaderSetup(
            train_loader=DataLoader(train_subset, batch_size=4, shuffle=True),
            val_loaders={
                "default": DataLoader(val_subset, batch_size=4, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(test_dataset, batch_size=4, shuffle=True),
            },
        )


T = TypeVar("T")


def random_train_test_validation_split_by_category(
    all_samples: list[T],
    categories: dict[str, Callable[[T], bool]],
    dataset_setup_func: Callable[[list[T]], Dataset],
    batch_size: int,
) -> DataLoaderSetup:
    categories_with_samples: dict[str, Dataset] = {}
    for category, match_func in categories.items():
        categories_with_samples[category] = dataset_setup_func([
            s for s in all_samples if match_func(s)
        ])

    category_with_datasets: dict[str, tuple[Subset, Subset, Subset]] = {}
    for category, samples in categories_with_samples.items():
        category_with_datasets[category] = torch.utils.data.random_split(
            samples,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )

    return DataLoaderSetup(
        train_loader=DataLoader(
            concatenate_datasets([d[0] for d in category_with_datasets.values()]),
            batch_size=batch_size,
            shuffle=True,
        ),
        val_loaders={
            c: DataLoader(d[1], batch_size=batch_size, shuffle=True)
            for c, d in category_with_datasets.items()
        },
        test_loaders={
            c: DataLoader(d[2], batch_size=batch_size, shuffle=True)
            for c, d in category_with_datasets.items()
        },
    )
