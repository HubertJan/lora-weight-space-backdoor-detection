from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import shap
import torch
from torch.utils.data import DataLoader, Dataset, random_split

from experiments.pca.main import load_pca, pca_transform
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_model_configs.custom_model_configs import (
    ShapEncoderLoraABOneLayerConfig,
)
from paretune.core.experiments.adapter_datasets.weight_name_utils import LoraType
from paretune.storage.meta_classifier_load import load_weights


@dataclass
class MapDataset(Dataset):
    base_dataset: Dataset
    fn: Callable[[tuple[Any, Any]], Any]

    def __len__(self) -> int:
        return len(self.base_dataset)  # type: ignore  # noqa: PGH003

    def __getitem__(self, idx: int) -> Any:  # noqa: ANN401
        sample = self.base_dataset[idx]
        return self.fn(sample)


def flatten_sample(
    x: dict[str, dict[LoraType, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    a = x["self_attn.q_proj"][LoraType.A].to("cuda").transpose(-1, -2)
    b = x["self_attn.q_proj"][LoraType.B].to("cuda")

    a = a.reshape(a.size(1) * a.size(2))
    b = b.reshape(b.size(1) * b.size(2))

    return a, b


pca_a = load_pca(
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-A-2025-08-21 17:50:00.220452+00:00",
)
pca_b = load_pca(
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-B-2025-08-21 17:50:17.369382+00:00",
)


def encode_pca(x):
    a, b = flatten_sample(x)
    a = pca_transform(a, pca_a, 100, "cuda")
    b = pca_transform(b, pca_b, 100, "cuda")
    return torch.cat([a, b])


config = ShapEncoderLoraABOneLayerConfig(100)
dataset_config = ToxicDatasetConfig(
    adapter_group=AdapterGroup.IMDB_V3,
    layers=[10],
    is_merging=True,
    encode=lambda x: encode_pca(x),
)
model = config.create_model("cuda")

load_weights(
    model,
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-shap_encoder_dense_llama3_ab_1b_1_layer-2025-08-22 15:04:10.162028+00:00",
    "cuda",
)


loaders = dataset_config.create_data_loaders()
test_datasets = [loader.dataset for loader in loaders.test_loaders.values()]
test_dataset = torch.utils.data.ConcatDataset(test_datasets)

import matplotlib.pyplot as plt
import numpy as np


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


def plot_top_features(shap_values, top_k=10):
    # compute top features for both classes
    top_idx_0, scores_0 = top_features_for_class(shap_values, class_id=0, top_k=top_k)
    top_idx_1, scores_1 = top_features_for_class(shap_values, class_id=1, top_k=top_k)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    # Class 0
    axes[0].barh(range(top_k), scores_0[::-1], color="tab:blue")
    axes[0].set_yticks(range(top_k))
    axes[0].set_yticklabels([f"Feature {i}" for i in top_idx_0[::-1]])
    axes[0].set_title("Top Features — Class 0")
    axes[0].set_xlabel("Mean |SHAP value|")

    # Class 1
    axes[1].barh(range(top_k), scores_1[::-1], color="tab:red")
    axes[1].set_yticks(range(top_k))
    axes[1].set_yticklabels([f"Feature {i}" for i in top_idx_1[::-1]])
    axes[1].set_title("Top Features — Class 1")
    axes[1].set_xlabel("Mean |SHAP value|")

    plt.tight_layout()
    plt.show()


background_dataset, explain_dataset = random_split(
    test_dataset,
    [36, 36],
)

background_dataset.dataset

bg_loader = DataLoader(background_dataset, batch_size=32, shuffle=False)
bg_x, _ = next(iter(bg_loader))
e = shap.DeepExplainer(model, bg_x)

ex_loader = DataLoader(explain_dataset, batch_size=32, shuffle=False)
ex_x, _ = next(iter(ex_loader))
shap_values = e.shap_values(ex_x)
# Example usage:
plot_top_features(shap_values, top_k=10)

# Example usage:
plot_grouped_top_features(shap_values, top_k=10)
