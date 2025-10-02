import shap
import torch
from torch.utils.data import random_split

from experiments.train_meta_classifier.scripts.pca.train_pca_classifier import (
    TorchTensorDatasetConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderConfig,
)
from paretune.storage.meta_classifier_load import load_weights

model_config = DeepEncoderConfig.default(
    100,
)

meta_classifier_name = "2025-09-19_06-18-58_meta-classifier_shared-pca_torch-dataset-imdb-v3-encoded-2025-09-19 06:09:39.578167+00:00_deep_encoder_dense_llama3_ab_1b_1_layer"


dataset_config = TorchTensorDatasetConfig(
    "imdb-v3-encoded-2025-09-19 06:09:39.578167+00:00",
)
model = model_config.create_model("cuda")

load_weights(
    model,
    meta_classifier_name,
    "cuda",
)

loaders = dataset_config.create_data_loaders(4)
test_dataset = torch.utils.data.ConcatDataset([
    loader.dataset
    for loader in [
        *loaders.test_loaders.values(),
        *loaders.val_loaders.values(),
        loaders.train_loader,
    ]
])

background_dataset, explain_dataset = random_split(
    test_dataset,
    [144, 143],
)

background_data = torch.stack(tensors=[x for (x, _) in background_dataset])
explainer = shap.DeepExplainer(model, background_data)

explain_data = torch.stack([x for (x, _) in explain_dataset])
shap_values = explainer.shap_values(explain_data)
