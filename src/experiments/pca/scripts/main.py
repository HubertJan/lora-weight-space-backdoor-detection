from experiments.pca.pca import compute_query_attention_pca
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig

compute_query_attention_pca(
    ToxicDatasetConfig(
        adapter_group=AdapterGroup.IMDB_V3,
        layers=[10],
        is_merging=True,
    ),
)
