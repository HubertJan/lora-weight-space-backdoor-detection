from experiments.autoencoder.main import train_autoencoder
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig

train_autoencoder(
    ToxicDatasetConfig(
        adapter_group=AdapterGroup.IMDB_V2,
        layers=[10],
        is_merging=False,
    ),
)
