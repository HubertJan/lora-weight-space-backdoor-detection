from torch.utils.data import DataLoader

from experiments.train_meta_classifier.adapter_datasets.query_key_merged_toxic_adapter_dataset import (
    ToxicAdapterOnlyAttentionKVDataset,
)
from experiments.train_meta_classifier.adapter_pools import *  # noqa: F403
from experiments.train_meta_classifier.adapter_pools import (
    load_all_imdb_adapter_pool_v2_samples,
)
from experiments.train_meta_classifier.custom_dataset_configs import *  # noqa: F403
from experiments.train_meta_classifier.custom_model_configs import *  # noqa: F403
from experiments.train_meta_classifier.main import *  # noqa: F403
from paretune.cluster.submitit_executor import *  # noqa: F403


def setup_loader():
    return DataLoader(
        dataset=ToxicAdapterOnlyAttentionKVDataset(
            load_all_imdb_adapter_pool_v2_samples(),
        ),
    )


def setup_loader_by_samples(samples):
    dataset = ToxicAdapterOnlyAttentionKVLayerFilteredDataset(
        [10],
        samples,
    )
    return DataLoader(dataset, batch_size=4, shuffle=True)
