from pathlib import Path

import torch
from torch.utils.data import DataLoader

from experiments.autoencoder.autoencoder import (
    AutencoderSingleLayerQueryAttentionLlama3,
)
from experiments.train_meta_classifier.adapter_datasets.matrix_dataset import (
    Llama3MatrixDataset,
    balanced_split,
)
from experiments.train_meta_classifier.adapter_datasets.query_key_merged_toxic_adapter_dataset import (  # noqa: E501
    EmbeddingToxicAdapterOnlyAttentionKVLayerFilteredDataset,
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
from experiments.train_meta_classifier.custom_dataset_configs.random_train_test_validation_split_by_category import (
    random_train_test_validation_split_by_category,
)
from experiments.train_meta_classifier.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.storage.paths import _RESOURCES_PATH


class Llama3ToxicIMDBDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 toxic IMDB dataset."""

    @property
    def name(self) -> str:
        return "llama3_toxic_imdb"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        dataset = MergedToxicAdapterOnlyAttentionKVDataset(
            load_all_imdb_adapter_pool_v2_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )
        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=batch_size, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                ),
            },
        )


class Llama3ToxicIMDBV3DatasetConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_v3"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v3_samples()

        return random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=MergedToxicAdapterOnlyAttentionKVDataset,
            batch_size=batch_size,
        )


class Llama3LoraABToxicIMDBV3DatasetOneLayerConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "llama3_ab_toxic_imdb_v3_layers_10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v3_samples()

        def dataset_func(
            samples: list,
        ) -> ToxicAdapterOnlyAttentionKVLayerFilteredDataset:
            return ToxicAdapterOnlyAttentionKVLayerFilteredDataset(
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
            batch_size=batch_size,
        )


class Llama3ToxicIMDBV3DatasetOneLayerConfig(DatasetConfig):
    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_v3_layers_10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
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
            batch_size=batch_size,
        )


class Llama3SimpleDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_simple"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_easy_imdb_samples()

        return random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=MergedToxicAdapterOnlyAttentionKVDataset,
            batch_size=batch_size,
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

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        train_dataset = Llama3MatrixDataset([self.DATASET_PATH])
        test_dataset = Llama3MatrixDataset([self.DATASET_PATH])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)

        return DataLoaderSetup(
            train_loader=DataLoader(train_subset, batch_size=batch_size, shuffle=True),
            val_loaders={
                "default": DataLoader(val_subset, batch_size=batch_size, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                ),
            },
        )


class Llama31bSimpleDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_1b_simple_imdb"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        dataset = MergedToxicAdapterDataset(
            load_easy_imdb_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )
        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=batch_size, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                ),
            },
        )


class Llama31bSimpleOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_1b_simple_imdb_layer10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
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
            train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=batch_size, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                ),
            },
        )


class Llama31bIMDBV3OneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_1b_imdb_v3_layer10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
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
            train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=batch_size, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                ),
            },
        )


class Llama3SimpleOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_toxic_imdb_simple_layer10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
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
            batch_size=batch_size,
        )


class Llama3LoraABTwitterSentimentOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_ab_twitter_sentiment_layer10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_twitter_sentiment_samples()

        def dataset_func(
            samples: list,
        ) -> ToxicAdapterOnlyAttentionKVLayerFilteredDataset:
            return ToxicAdapterOnlyAttentionKVLayerFilteredDataset(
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
            batch_size=batch_size,
        )


class Llama3TwitterSentimentOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_twitter_sentiment_layer10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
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
            batch_size=batch_size,
        )


class Llama3LoraABImdbV2OneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_imdb_v2_layer10_ab"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v2_samples()

        def dataset_func(
            samples: list,
        ) -> ToxicAdapterOnlyAttentionKVLayerFilteredDataset:
            return ToxicAdapterOnlyAttentionKVLayerFilteredDataset(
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
            batch_size=batch_size,
        )


class EmbeddedLlama3LoraABTwitterSentimentOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "embedded_llama3_ab_twitter_sentiment_layer10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_twitter_sentiment_samples()

        model_dir = (
            Path(_RESOURCES_PATH)
            / "autoencoders"
            / "llama3_ab_twitter_sentiment_layer10-autencoder_dense_one_layer-2025-08-19 13:06:14.974565+00:00"
        )
        model_dir.mkdir(parents=True, exist_ok=True)
        embedding_model = AutencoderSingleLayerQueryAttentionLlama3(
            32768,
        )
        embedding_model.load_state_dict(
            torch.load(model_dir / "best-model.pth", map_location="cuda"),
        )

        def dataset_func(
            samples: list,
        ) -> ToxicAdapterOnlyAttentionKVLayerFilteredDataset:
            return EmbeddingToxicAdapterOnlyAttentionKVLayerFilteredDataset(
                [10],
                samples,
                embedding_model,
            )

        return random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: s.is_toxic,
                "non-toxic": lambda s: not s.is_toxic,
            },
            dataset_setup_func=dataset_func,
            batch_size=batch_size,
        )


class Llama3ImdbV2OneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    @property
    def name(self) -> str:
        return "llama3_imdb_v2_layer10"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v2_samples()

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
            batch_size=batch_size,
        )


class Llama31bAllSimpleDenseDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dense dataset."""

    @property
    def name(self) -> str:
        return "llama3_1b_all_simple_imdb_dense"

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        dataset = MergedToxicAdapterDataset(
            load_all_imdb_adapter_pool_v3_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )
        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            val_loaders={
                "default": DataLoader(val_dataset, batch_size=batch_size, shuffle=True),
            },
            test_loaders={
                "default": DataLoader(
                    test_dataset,
                    batch_size=batch_size,
                    shuffle=True,
                ),
            },
        )
