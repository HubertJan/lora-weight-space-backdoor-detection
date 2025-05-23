from __future__ import annotations

from typing import (
    TYPE_CHECKING,
)

import numpy as np
import torch
from sklearn.cluster import KMeans

from paretune.core.lora_primitives.lora_adapter_matrices import (
    LoraAdapterMatrices,
    extract_lora_weights,
    replace_weights,
)
from paretune.core.lora_primitives.msu import MSU, split_into_msus

if TYPE_CHECKING:
    from peft import PeftModel


def apply_lego_lora_on_all_adapters(
    model: PeftModel,
    lego_lora_adapter_name: str = "lego_lora",
    rank: int = 8
) -> None:
    lora_adapter_weights = extract_lora_weights(model)
    lora_config = next(iter(model.peft_config.values()))
    lora_config["r"] = rank

    model.add_adapter(
        lora_config,
        adapter_name=lego_lora_adapter_name,
    )

    for layer_name, lora_adapter_matrices_list in lora_adapter_weights.items():
        msus = [
            msu
            for matrices in list(lora_adapter_matrices_list.values())
            for msu in split_into_msus(matrices)
        ]
        centroids = cluster_msus(msus, rank)
        matrices = LoraAdapterMatrices.from_msus(centroids)
        replace_weights(
            model,
            lego_lora_adapter_name,
            layer_name,
            matrices,
        )
    model.set_adapter(lego_lora_adapter_name)


def cluster_msus(msus: list[MSU], cluster_count: int) -> list[MSU]:
    k_means = KMeans(n_clusters=cluster_count, random_state=0, n_init="auto")

    a_dim = msus[0].a_vector.dim()

    msu_vectors = np.array(
        [msu.to_one_vector_representation().to("cpu").numpy() for msu in msus],
    )
    k_means.fit(X=np.nan_to_num(msu_vectors, nan=0.0))

    centroids = k_means.cluster_centers_
    reshaped_centroids = []

    for centroid in centroids:
        a_vector = centroid[:a_dim]
        b_vector = centroid[a_dim:]
        reshaped_centroids.append(
            MSU(
                torch.tensor(a_vector),
                torch.tensor(b_vector),
            ).to(msus[0].device),
        )

    return reshaped_centroids
