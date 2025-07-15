from torch.utils.data import DataLoader

from experiments.train_meta_classifier.dataset import (
    QueryKeyMergedToxicAdapterDataset,
    load_all_adapter_samples,
)


def setup_loader():
    return DataLoader(
        dataset=QueryKeyMergedToxicAdapterDataset(load_all_adapter_samples()),
    )
