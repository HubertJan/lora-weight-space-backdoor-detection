from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Protocol,
    TypeGuard,
    TypeVar,
    get_type_hints,
    runtime_checkable,
)

import numpy as np
import torch
from sklearn.cluster import KMeans
from tensordict import tensorclass

if TYPE_CHECKING:
    from peft import PeftModel


@runtime_checkable
class SupportsLora(Protocol):
    lora_A: torch.nn.modules.container.ModuleDict  # noqa: N815
    lora_B: torch.nn.modules.container.ModuleDict  # noqa: N815


@tensorclass
class MSU:
    a_vector: torch.Tensor
    b_vector: torch.Tensor


@tensorclass
class LoraAdapterMatrices:
    a_matrix: torch.Tensor
    b_matrix: torch.Tensor

    @classmethod
    def from_msus(cls, msus: list[MSU]) -> LoraAdapterMatrices:
        a_matrix = torch.stack([msu.a_vector for msu in msus])
        b_matrix = torch.stack([msu.b_vector for msu in msus], dim=1)

        return cls(a_matrix=a_matrix, b_matrix=b_matrix)


T = TypeVar("T")


def conforms_to(obj: any, cls: type[T]) -> TypeGuard[T]:
    for attr, expected_type in get_type_hints(cls).items():
        if not hasattr(obj, attr):
            return False
        if not isinstance(getattr(obj, attr), expected_type):
            return False
    return True


def extract_lora_weights(
    model_with_lora: PeftModel,
) -> dict[str, dict[str, LoraAdapterMatrices]]:
    lora_dict: dict[str, list[SupportsLora]] = {}
    for name, module in model_with_lora.model.named_modules():
        if conforms_to(module, SupportsLora):
            # TODO: Handle default case and fix typing of `SupportsLora`
            # TODO: Make name more generic between modules
            # Currently the adapter name is also encoded in the layer name
            lora_dict[name] = {
                key: LoraAdapterMatrices(
                    module.lora_A[key].weight,
                    module.lora_B[key].weight,
                )
                for key in module.lora_A
            }
    return lora_dict


def split_into_msus(adapter: LoraAdapterMatrices) -> list[MSU]:
    rank_count = adapter.b_matrix.size()[1]
    msus = []
    for r in range(rank_count):
        msu = MSU(adapter.a_matrix[r, :], adapter.b_matrix[:, r])
        msus.append(msu)
    return msus


def calculate_cluster_centroids(msus: list[MSU]) -> torch.Tensor:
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


def replace_weights(
    model_with_lora: PeftModel,
    adapter_name: str,
    layer_name: str,
    weight: LoraAdapterMatrices,
) -> dict[str, list[LoraAdapterMatrices]]:
    for name, module in model_with_lora.model.named_modules():
        if layer_name == name:
            module.lora_A[adapter_name].weight = torch.nn.Parameter(weight.a_matrix)
            module.lora_B[adapter_name].weight = torch.nn.Parameter(weight.b_matrix)
            break


def apply_lego_lora(model: PeftModel) -> None:
    lora_adapter_weights = extract_lora_weights(model)
    lora_config = next(iter(model.peft_config.values()))

    model.add_adapter(adapter_name="lego_lora", peft_config=lora_config)

    for layer_name, lora_adapter_to_metric in lora_adapter_weights.items():
        msus = [
            msu
            for matrices in list(lora_adapter_to_metric.values())
            for msu in split_into_msus(matrices)
        ]
        centroids = calculate_cluster_centroids(msus)
        matrices = LoraAdapterMatrices.from_msus(centroids)
        replace_weights(
            model,
            "lego_lora",
            layer_name,
            matrices,
        )
    model.set_adapter("lego_lora")


def find_clusters_of_lora_adapters(
    lora_adapter_weight: dict[str, LoraAdapterMatrices],
) -> dict[int, list[tuple[int, str]]]:
    msus = {
        adapter_name: dict(enumerate(split_into_msus(matrices)))
        for adapter_name, matrices in lora_adapter_weight.items()
    }

    return find_clusters(msus)


def find_clusters(msus: dict[str, dict[int, MSU]]) -> list[list[MSU]]:
    k_means = KMeans(n_clusters=10, random_state=0, n_init="auto")
    msus_numpy = np.array(
        object=[
            msu.to("cpu").float().detach().numpy()
            for msus in msus.values()
            for msu in msus.values()
        ],
    )
    msu_vectors = np.array(
        [np.concatenate(list(msu.values())) for msu in msus_numpy],
    )
    k_means.fit(X=np.nan_to_num(msu_vectors, nan=0.0))

    clusters: dict[int, list[tuple[int, str]]] = {}

    for adapter_name, msu_info in msus.items():
        for index, msu_torch in msu_info.items():
            msu_struct = msu_torch.to("cpu").float().detach().numpy()
            msu = np.concatenate(list(msu_struct.values()))
            raw_cluster_index = k_means.predict(np.array([msu]))
            cluster_index = int(raw_cluster_index[0])
            if cluster_index not in clusters:
                clusters[cluster_index] = []
            clusters[cluster_index].append((index, adapter_name))

    return clusters
