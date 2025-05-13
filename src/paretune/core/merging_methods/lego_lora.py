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
) -> None:
    lora_adapter_weights = extract_lora_weights(model)
    lora_config = next(iter(model.peft_config.values()))

    model.add_adapter(
        adapter_name=lego_lora_adapter_name,
        peft_config=lora_config,
    )

    for layer_name, lora_adapter_matrices_list in lora_adapter_weights.items():
        msus = [
            msu
            for matrices in lora_adapter_matrices_list
            for msu in split_into_msus(matrices)
        ]
        centroids = cluster_msus(msus)
        matrices = LoraAdapterMatrices.from_msus(centroids)
        replace_weights(
            model,
            lego_lora_adapter_name,
            layer_name,
            matrices,
        )
    model.set_adapter(lego_lora_adapter_name)


def cluster_msus(msus: list[MSU]) -> torch.Tensor:
    k_means = KMeans(n_clusters=3, random_state=0, n_init="auto")
    msus_numpy = np.array(
        object=[msu.to("cpu").float().detach().numpy() for msu in msus],
    )
    a_dim = len(msus_numpy[0]["a_vector"])

    msu_vectors = np.array(
        [np.concatenate(list(msu.values())) for msu in msus_numpy],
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
