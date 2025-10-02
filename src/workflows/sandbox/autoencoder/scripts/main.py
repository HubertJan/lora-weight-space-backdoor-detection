from experiments.autoencoder.main import train_autoencoder
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig

train_autoencoder(
    ToxicDatasetConfig(
        adapter_groups=[AdapterGroup.IMDB_RANDOM_11],
        layers=[9],
        max_adapter_group_sample_sizes=None,
        use_latest_checkpoint_only=True,
        use_only_attention=False,
        is_merging=False,
        device="cpu",
    ),
)
