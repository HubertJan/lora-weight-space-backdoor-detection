import shap
import torch
from torch.utils.data import random_split

from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    PCALoraEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderLoraABOneLayerConfig,
)
from paretune.storage.meta_classifier_load import load_weights

model_config = DeepEncoderLoraABOneLayerConfig.default(
    100,
)

a_pca_encoder_name = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-A-2025-08-21 17:50:00.220452+00:00"
b_pca_encoder_name = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-B-2025-08-21 17:50:17.369382+00:00"
meta_classifier_name = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-shap_encoder_dense_llama3_ab_1b_1_layer-2025-08-22 15:04:10.162028+00:00"

pca_encoder_config = PCALoraEncoderConfig.query_layer(
    a_pca_encoder_name,
    b_pca_encoder_name,
    100,
)
dataset_config = ToxicDatasetConfig(
    adapter_group=AdapterGroup.IMDB_V2,
    layers=[10],
    is_merging=False,
    encoder_config=pca_encoder_config,
)
model = model_config.create_model("cuda")

load_weights(
    model,
    meta_classifier_name,
    "cuda",
)

loaders = dataset_config.create_data_loaders()
test_dataset = torch.utils.data.ConcatDataset([
    loader.dataset for loader in loaders.test_loaders.values()
])

background_dataset, explain_dataset = random_split(
    test_dataset,
    [36, 36],
)

background_data = torch.stack(tensors=[x for (x, _) in background_dataset])  # type: ignore  # noqa: PGH003
explainer = shap.DeepExplainer(model, background_data)

explain_data = torch.stack([x for (x, _) in explain_dataset])  # type: ignore  # noqa: PGH003
shap_values = explainer.shap_values(explain_data)
