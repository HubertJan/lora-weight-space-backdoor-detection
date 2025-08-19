from torch.utils.data import DataLoader

from experiments.train_meta_classifier.adapter_datasets.query_key_merged_toxic_adapter_dataset import *  # noqa: F403
from experiments.train_meta_classifier.adapter_pools import *  # noqa: F403
from experiments.train_meta_classifier.adapter_pools import (
    load_all_imdb_adapter_pool_v2_samples,
)
from experiments.train_meta_classifier.custom_dataset_configs.llama3 import *  # noqa: F403
from experiments.train_meta_classifier.custom_model_configs import *  # noqa: F403
from experiments.train_meta_classifier.main import *  # noqa: F403
from experiments.train_meta_classifier.training_group import *  # noqa: F403
from paretune.cluster.submitit_executor import *  # noqa: F403


def setup_loader():  # noqa: ANN201
    return DataLoader(
        dataset=MergedToxicAdapterOnlyAttentionKVDataset(  # noqa: F405
            load_all_imdb_adapter_pool_v2_samples(),
        ),
    )


def setup_loader_by_samples(samples: list):  # noqa: ANN201
    dataset = MergedToxicAdapterOnlyAttentionKVLayerFilteredDataset(  # noqa: F405
        [10],
        samples,
    )
    return DataLoader(dataset, batch_size=4, shuffle=True)


train_meta_classifier(
    MetaClassifier(),
    Llama3LoraABImdbV2OneLayerDatasetConfig(),
    Llama31bLoraABOneLayerQueryAttentionConfig(),
)
