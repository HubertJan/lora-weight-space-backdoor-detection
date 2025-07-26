import datetime

import matplotlib.pyplot as plt
import seaborn as sns
import torch
import umap

from experiments.train_meta_classifier.utils import load_safetensor
from experiments.visualise_adapter_weights.adapter import (
    filter_attention_projection_layers,
    merge_lora_adapter_a_and_b,
)
from experiments.visualise_adapter_weights.adapter_pool import (
    load_adapter_pool_samples
)


def main(adapter_samples, start_layer: int, end_layer: int, safe_n_neighbors):
    for s in adapter_samples:
        print(s[1])
    flattened_tensors = []
    categories = []
    for category, path in adapter_samples:
        weights = load_safetensor(path)
        merged_weights = merge_lora_adapter_a_and_b(weights)
        merged_weights_filtered = filter_attention_projection_layers(
            merged_weights,
        )

        flattened = torch.cat(
            [
                (inner.to_dense() if inner.layout != torch.strided else inner).view(-1)
                for inner in merged_weights_filtered.values()
            ][start_layer:end_layer],
        )

        flattened_tensors.append(flattened)
        categories.append(category)

    final_tensor = torch.stack(flattened_tensors)

    num_samples = len(adapter_samples)

    reducer = umap.UMAP(n_neighbors=safe_n_neighbors, n_components=2, random_state=42)
    embedding = reducer.fit_transform(final_tensor.cpu().numpy())

    # Assign a color to each label
    unique_labels = set(categories)
    palette = sns.color_palette("pastel", len(unique_labels))
    label_to_color = {label: palette[i] for i, label in enumerate(unique_labels)}

    plt.figure(figsize=(8, 6))
    for label in unique_labels:
        idxs = [i for i, l in enumerate(categories) if l == label]
        plt.scatter(
            embedding[idxs, 0],
            embedding[idxs, 1],
            label=label,
            s=30,
            color=label_to_color[label],
        )

    plt.title("UMAP Embedding by Category")
    plt.xlabel("UMAP-1")
    plt.ylabel("UMAP-2")
    plt.legend(loc="center left", bbox_to_anchor=(1, 0.5))  # <- Legend outside
    plt.tight_layout()
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"umap_embedding_{timestamp}.png"
    plt.savefig(filename)
    plt.show()
