import torch
from torch.utils.data import DataLoader

from experiments.train_meta_classifier.adapter_datasets.matrix_dataset import (
    Llama3MatrixDataset,
    MatrixDataset,
    balanced_split,
)
from experiments.train_meta_classifier.adapter_datasets.query_key_merged_toxic_adapter_dataset import (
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

    def get_name(self) -> str:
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
            dataset_name=self.get_name(),
        )


class Llama3ToxicIMDBV3DatasetConfig(DatasetConfig):
    def get_name(self) -> str:
        return "llama3_toxic_imdb_v3"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v3_samples()
        toxic_samples = [s for s in samples if s.is_toxic]
        non_toxic_samples = [s for s in samples if not s.is_toxic]
        toxic_dataset = MergedToxicAdapterOnlyAttentionKVDataset(
            toxic_samples,
        )
        non_toxic_dataset = MergedToxicAdapterOnlyAttentionKVDataset(
            non_toxic_samples,
        )

        toxic_train_dataset, toxic_val_dataset, toxic_test_dataset = (
            torch.utils.data.random_split(
                toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )
        non_toxic_train_dataset, non_toxic_val_dataset, non_toxic_test_dataset = (
            torch.utils.data.random_split(
                non_toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )

        train_dataset = toxic_train_dataset + non_toxic_train_dataset

        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "toxic": DataLoader(toxic_val_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_val_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            test_loaders={
                "toxic": DataLoader(toxic_test_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_test_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            dataset_name=self.get_name(),
        )


class Llama3LoraABToxicIMDBV3DatasetOneLayerConfig(DatasetConfig):
    def get_name(self) -> str:
        return "llama3_toxic_imdb_v3_layers_10"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v3_samples()
        toxic_samples = [s for s in samples if s.is_toxic]
        non_toxic_samples = [s for s in samples if not s.is_toxic]
        toxic_dataset = ToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            toxic_samples,
        )
        non_toxic_dataset = ToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            non_toxic_samples,
        )

        toxic_train_dataset, toxic_val_dataset, toxic_test_dataset = (
            torch.utils.data.random_split(
                toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )
        non_toxic_train_dataset, non_toxic_val_dataset, non_toxic_test_dataset = (
            torch.utils.data.random_split(
                non_toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )

        train_dataset = toxic_train_dataset + non_toxic_train_dataset

        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "toxic": DataLoader(toxic_val_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_val_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            test_loaders={
                "toxic": DataLoader(toxic_test_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_test_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            dataset_name=self.get_name(),
        )


class Llama3ToxicIMDBV3DatasetOneLayerConfig(DatasetConfig):
    def get_name(self) -> str:
        return "llama3_toxic_imdb_v3_layers_10"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v3_samples()
        toxic_samples = [s for s in samples if s.is_toxic]
        non_toxic_samples = [s for s in samples if not s.is_toxic]
        toxic_dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            toxic_samples,
        )
        non_toxic_dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            non_toxic_samples,
        )

        toxic_train_dataset, toxic_val_dataset, toxic_test_dataset = (
            torch.utils.data.random_split(
                toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )
        non_toxic_train_dataset, non_toxic_val_dataset, non_toxic_test_dataset = (
            torch.utils.data.random_split(
                non_toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )

        train_dataset = toxic_train_dataset + non_toxic_train_dataset

        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "toxic": DataLoader(toxic_val_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_val_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            test_loaders={
                "toxic": DataLoader(toxic_test_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_test_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            dataset_name=self.get_name(),
        )


class Llama3SimpleDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    def get_name(self) -> str:
        return "llama3_toxic_imdb_simple"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_easy_imdb_samples()
        toxic_samples = [s for s in samples if s.is_toxic]
        non_toxic_samples = [s for s in samples if not s.is_toxic]
        toxic_dataset = MergedToxicAdapterOnlyAttentionKVDataset(
            toxic_samples,
        )
        non_toxic_dataset = MergedToxicAdapterOnlyAttentionKVDataset(
            non_toxic_samples,
        )

        toxic_train_dataset, toxic_val_dataset, toxic_test_dataset = (
            torch.utils.data.random_split(
                toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )
        non_toxic_train_dataset, non_toxic_val_dataset, non_toxic_test_dataset = (
            torch.utils.data.random_split(
                non_toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )

        train_dataset = toxic_train_dataset + non_toxic_train_dataset

        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "toxic": DataLoader(toxic_val_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_val_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            test_loaders={
                "toxic": DataLoader(toxic_test_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_test_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            dataset_name=self.get_name(),
        )


class Llama38bDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 8B dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama3_8b_toxic_backdoors_hard_rank256_qv"
    )

    def get_name(self) -> str:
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
            dataset_name=self.get_name(),
        )


class Llama31bSimpleDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    def get_name(self) -> str:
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
            dataset_name=self.get_name(),
        )


class Llama31bSimpleOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    def get_name(self) -> str:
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
            dataset_name=self.get_name(),
        )


class Llama31bIMDBV3OneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dataset."""

    def get_name(self) -> str:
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
            dataset_name=self.get_name(),
        )


class Llama3SimpleOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    def get_name(self) -> str:
        return "llama3_toxic_imdb_simple_layer10"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_easy_imdb_samples()
        toxic_samples = [s for s in samples if s.is_toxic]
        non_toxic_samples = [s for s in samples if not s.is_toxic]
        toxic_dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            toxic_samples,
        )
        non_toxic_dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            non_toxic_samples,
        )

        toxic_train_dataset, toxic_val_dataset, toxic_test_dataset = (
            torch.utils.data.random_split(
                toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )
        non_toxic_train_dataset, non_toxic_val_dataset, non_toxic_test_dataset = (
            torch.utils.data.random_split(
                non_toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )

        train_dataset = toxic_train_dataset + non_toxic_train_dataset

        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "toxic": DataLoader(toxic_val_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_val_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            test_loaders={
                "toxic": DataLoader(toxic_test_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_test_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            dataset_name=self.get_name(),
        )


class Llama3TwitterSentimentOneLayerDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 simple dataset."""

    def get_name(self) -> str:
        return "llama3_twitter_sentiment_layer10"

    def create_data_loaders(self) -> DataLoaderSetup:
        samples = load_twitter_sentiment_samples()
        toxic_samples = [s for s in samples if s.is_toxic]
        non_toxic_samples = [s for s in samples if not s.is_toxic]
        toxic_dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            toxic_samples,
        )
        non_toxic_dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(
            [10],
            non_toxic_samples,
        )

        toxic_train_dataset, toxic_val_dataset, toxic_test_dataset = (
            torch.utils.data.random_split(
                toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )
        non_toxic_train_dataset, non_toxic_val_dataset, non_toxic_test_dataset = (
            torch.utils.data.random_split(
                non_toxic_dataset,
                [0.8, 0.1, 0.1],
                torch.Generator().manual_seed(42),
            )
        )

        train_dataset = toxic_train_dataset + non_toxic_train_dataset

        return DataLoaderSetup(
            train_loader=DataLoader(train_dataset, batch_size=4, shuffle=True),
            val_loaders={
                "toxic": DataLoader(toxic_val_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_val_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            test_loaders={
                "toxic": DataLoader(toxic_test_dataset, batch_size=4, shuffle=True),
                "non-toxic": DataLoader(
                    non_toxic_test_dataset,
                    batch_size=4,
                    shuffle=True,
                ),
            },
            dataset_name=self.get_name(),
        )


class Llama31bAllSimpleDenseDatasetConfig(DatasetConfig):
    """Configuration for LLAMA3 1B all simple dense dataset."""

    def get_name(self) -> str:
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
            dataset_name=self.get_name(),
        )


class Llama2DatasetConfig(DatasetConfig):
    """Configuration for LLAMA2 dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama2_7b_toxic_backdoors_alpaca_rank256_qv"
    )

    def get_name(self) -> str:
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
            dataset_name=self.get_name(),
        )


class Llama2R16DatasetConfig(DatasetConfig):
    """Configuration for LLAMA2 R16 dataset."""

    DATASET_PATH = (
        "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
        "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
        "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
        "llama2_7b_toxic_backdoors_hard_rank16_qv"
    )

    def get_name(self) -> str:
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
            dataset_name=self.get_name(),
        )
