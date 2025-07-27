from torch.utils.data import DataLoader

from experiments.train_meta_classifier.adapter_pool import (
    load_all_imdb_adapter_pool_v2_samples,
)
from experiments.train_meta_classifier.query_key_merged_toxic_adapter_dataset import (
    QueryKeyMergedToxicAdapterDataset,
)
from paretune.cluster.submitit_executor import *


def setup_loader():
    return DataLoader(
        dataset=QueryKeyMergedToxicAdapterDataset(
            load_all_imdb_adapter_pool_v2_samples(),
        ),
    )
