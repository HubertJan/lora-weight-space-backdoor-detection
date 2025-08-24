from experiments.pca.pca import compute_composed_query_attention_pca
from paretune.applications import custom_dataset_configs
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup

for group in [
    AdapterGroup.AG_NEWS,
    AdapterGroup.TWITTER,
]:
    p = compute_composed_query_attention_pca(
        str(group),
        custom_dataset_configs.llama3.ToxicDatasetConfig(
            group,
            layers=[10],
        ),
    )
    print(f'PCA for "{group}" at {p}')
