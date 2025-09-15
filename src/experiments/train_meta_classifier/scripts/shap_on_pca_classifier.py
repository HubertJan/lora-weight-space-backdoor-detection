import math
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from torch.utils.data import random_split

from experiments.train_meta_classifier.scripts.pca_classifier_jobs import (
    MultiAdapterGroupToxicDatasetConfig,
)
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    PCAComposedLoraEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderOneLayerConfig,
    LinearEncoderOneLayerConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.storage.meta_classifier_load import load_weights

SHARED_PCA = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3_llama3_1b_lora_ag_news-ag_news_random_twitter-sentiment-_10__onlyatt-0-all-2025-08-25 14:18:07.369299+00:00"

REPRESENTATION_SIZE = 576

DEEP_CLASSIFIER_NAME = "2025-08-25_16-18-59_meta-classifier_shared-pca_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__onlyatt-1_deep_encoder_dense_llama3_ab_1b_1_layer"
LINEAR_CLASSIFIER_NAME = "2025-08-25_15-51-56_meta-classifier_shared-pca_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__onlyatt-1_linear_encoder_dense_llama3_ab_1b_1_layer"

LINEAR2_CLASSIFIER_NAME = "2025-08-25_16-44-34_meta-classifier_shared-pca_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3_10__onlyatt-1_linear_encoder_dense_llama3_ab_1b_1_layer"

DEEP_V3_NAME = "2025-08-25_17-02-26_meta-classifier_shared-pca_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3_10__onlyatt-1_deep_encoder_dense_llama3_ab_1b_1_layer"

DEEP_MIXED_NAME = "2025-08-25_19-15-04_meta-classifier_shared-pca_multi-dataset_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3_10__onlyatt-1_deep_encoder_dense_llama3_ab_1b_1_layer"


DEEP_AG_NAME = "2025-08-25_17-26-06_meta-classifier_shared-pca_llama3_1b_lora_ag_news-ag_news_random_10__onlyatt-1_deep_encoder_dense_llama3_ab_1b_1_layer"

pca_encoder_config = PCAComposedLoraEncoderConfig(
    SHARED_PCA,
    layer_type=str(Llama3ModuleType.QUERY_ATTENTION),
    top_k_rank=REPRESENTATION_SIZE,
)


dataset_configs = {
    g: ToxicDatasetConfig(
        adapter_group=g,
        layers=[10],
        is_merging=False,
        encoder_config=pca_encoder_config,
    )
    for g in [AdapterGroup.IMDB_V2, AdapterGroup.IMDB_V3, AdapterGroup.AG_NEWS]
}

multi_dataset_config = MultiAdapterGroupToxicDatasetConfig(
    adapter_groups=[AdapterGroup.IMDB_V2, AdapterGroup.IMDB_V3],
    layers=[10],
    is_merging=False,
    encoder_config=pca_encoder_config,
)

deep_model_config = DeepEncoderOneLayerConfig.default(
    REPRESENTATION_SIZE,
)
linear_model_config = LinearEncoderOneLayerConfig(
    REPRESENTATION_SIZE,
)

NAME_TO_GROUP = {
    AdapterGroup.IMDB_V2: DEEP_CLASSIFIER_NAME,
    AdapterGroup.IMDB_V3: DEEP_V3_NAME,
    AdapterGroup.AG_NEWS: DEEP_AG_NAME,
    (AdapterGroup.IMDB_V2, AdapterGroup.IMDB_V3): DEEP_MIXED_NAME,
}

deep_models: dict[str, Any] = {}

for name in [DEEP_CLASSIFIER_NAME, DEEP_V3_NAME, DEEP_AG_NAME, DEEP_MIXED_NAME]:
    deep_models[name] = deep_model_config.create_model("cuda")
    load_weights(
        deep_models[name],
        name,
        "cuda",
    )

linear_models: dict[str, Any] = {}

for name in [LINEAR_CLASSIFIER_NAME, LINEAR2_CLASSIFIER_NAME]:
    linear_models[name] = linear_model_config.create_model("cuda")
    load_weights(
        linear_models[name],
        name,
        "cuda",
    )


def setup_explainer_datasets(dataset_config):
    loaders = dataset_config.create_data_loaders()
    test_dataset = torch.utils.data.ConcatDataset([
        loader.dataset for loader in loaders.test_loaders.values()
    ])

    lengths = [len(test_dataset) // 2, int(math.ceil(len(test_dataset) / 2))]

    background_dataset, explain_dataset = random_split(
        test_dataset,
        lengths,
    )
    background_data = torch.stack(tensors=[x for (x, _) in background_dataset])  # type: ignore  # noqa: PGH003
    explain_data = torch.stack([x for (x, _) in explain_dataset])  # type: ignore  # noqa: PGH003
    return background_data, explain_data


datas = {
    group: setup_explainer_datasets(config) for group, config in dataset_configs.items()
}
datas[(AdapterGroup.IMDB_V2, AdapterGroup.IMDB_V3)] = setup_explainer_datasets(
    multi_dataset_config,
)

deep_explainers = {
    group: shap.DeepExplainer(deep_models[NAME_TO_GROUP[group]], data[0])
    for group, data in datas.items()
}

linear_explainers = {
    LINEAR_CLASSIFIER_NAME: shap.DeepExplainer(
        linear_models[LINEAR_CLASSIFIER_NAME],
        datas[AdapterGroup.IMDB_V2][0],
    ),
    LINEAR2_CLASSIFIER_NAME: shap.DeepExplainer(
        linear_models[LINEAR2_CLASSIFIER_NAME],
        datas[AdapterGroup.IMDB_V2][0],
    ),
}

deep_shap_values = {
    group: explainer.shap_values(datas[group][1])
    for group, explainer in deep_explainers.items()
}
linear_shap_values = {
    name: explainer.shap_values(datas[AdapterGroup.IMDB_V2][1])
    for name, explainer in linear_explainers.items()
}


def compute_feature_importance(shap_values, class_id=1):
    """Compute mean absolute SHAP importance per feature for one model & class."""
    shap_class = shap_values[:, :, class_id]  # (n_samples, n_features)
    return np.abs(shap_class).mean(axis=0)  # (n_features,)


def plot_model_comparison(shap_values_model1, shap_values_model2, class_id=1, top_k=10):
    # importance per model
    imp1 = compute_feature_importance(shap_values_model1, class_id)
    imp2 = compute_feature_importance(shap_values_model2, class_id)

    # pick top-k features from model 1 and model 2 (union of both)
    top_idx_1 = np.argsort(imp1)[-top_k:]
    top_idx_2 = np.argsort(imp2)[-top_k:]
    all_features = list(set(top_idx_1) | set(top_idx_2))

    # gather scores for both models
    scores1 = [imp1[f] for f in all_features]
    scores2 = [imp2[f] for f in all_features]

    # plotting
    x = np.arange(len(all_features))
    width = 0.35

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width / 2, scores1, width, label="Model 1", color="tab:blue")
    ax.bar(x + width / 2, scores2, width, label="Model 2", color="tab:orange")

    ax.set_xticks(x)
    ax.set_xticklabels([f"F{f}" for f in all_features], rotation=45, ha="right")
    ax.set_ylabel("Mean |SHAP value|")
    ax.set_title(f"Top {top_k} Features for Class {class_id} (Model Comparison)")
    ax.legend()

    plt.tight_layout()
    plt.show()


def top_features_for_class(shap_values, class_id=1, top_k=10):
    """Get the top-k most important features for a given class,
    based on mean absolute SHAP values across all samples.
    """
    shap_class = shap_values[:, :, class_id]  # shape: (n_samples, n_features)
    feature_importance = np.abs(shap_class).mean(axis=0)  # (n_features,)
    top_idx = np.argsort(feature_importance)[-top_k:][::-1]
    top_scores = feature_importance[top_idx]
    return top_idx, top_scores


def plot_grouped_top_features(shap_values, top_k=10):
    # get top features for each class
    top_idx_0, scores_0 = top_features_for_class(shap_values, class_id=0, top_k=top_k)
    top_idx_1, scores_1 = top_features_for_class(shap_values, class_id=1, top_k=top_k)

    # union of features appearing in either top list
    all_features = list(set(top_idx_0) | set(top_idx_1))

    # get importance scores for these features
    shap_class0 = np.abs(shap_values[:, :, 0]).mean(axis=0)
    shap_class1 = np.abs(shap_values[:, :, 1]).mean(axis=0)

    scores_class0 = [shap_class0[f] for f in all_features]
    scores_class1 = [shap_class1[f] for f in all_features]

    # plotting
    x = np.arange(len(all_features))  # feature positions
    width = 0.4

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(x - width / 2, scores_class0, width, label="Class 0", color="tab:blue")
    ax.bar(x + width / 2, scores_class1, width, label="Class 1", color="tab:red")

    ax.set_xticks(x)
    ax.set_xticklabels([f"F{f}" for f in all_features], rotation=45, ha="right")
    ax.set_ylabel("Mean |SHAP value|")
    ax.set_title(f"Top {top_k} Features per Class (Comparison)")
    ax.legend()

    plt.tight_layout()
    plt.show()
