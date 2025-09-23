import types
from dataclasses import dataclass
from typing import Any, Self

import torch

from experiments.pca.tiny_pca import (
    encode_sample_with_tiny_pcas,
    load_pcas_from_disk,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType


@dataclass
class TinyPCAsLoraEncoderConfig(EncoderConfig):
    pca_encoder_key: str
    module_types: set[Llama3ModuleType]
    layers: list[int]
    device: str = "cuda"
    max_rank_per_pca: int = 100

    @classmethod
    def query_layer(
        cls,
        pca_encoder_key: str,
        layer: int,
    ) -> Self:
        return cls(
            pca_encoder_key,
            {Llama3ModuleType.QUERY_ATTENTION},
            [layer],
        )

    def __post_init__(self) -> None:
        self.pcas = load_pcas_from_disk(self.pca_encoder_key)

    @property
    def effective_rank_per_pca(self) -> int:
        pca_max_rank_per_pca = next(iter(self.pcas.values())).n_components_
        return max(pca_max_rank_per_pca, self.max_rank_per_pca)

    @property
    def effective_rank(self) -> int:
        pca_max_rank_per_pca = next(iter(self.pcas.values())).n_components_
        return max(pca_max_rank_per_pca, self.max_rank_per_pca)

    def to_dict(self) -> dict:
        return {
            "dataset_encoder_type": "tiny-pcas",
            "dataset_encoder_pca": self.pca_encoder_key,
            "dataset_encoder_rank_per_pca": self.effective_rank_per_pca,
            "dataset_encoder_rank": self.effective_rank,
            "dataset_encoder_layer_types": [str(t) for t in self.module_types],
            "dataset_encoder_layers": self.module_types,
        }

    def encode(self, sample: Any, idx: int) -> Any:  # noqa: ANN401, ARG002
        return encode_sample_with_tiny_pcas(
            sample,
            self.pcas,
            module_types=self.module_types,
            layer_count=1,
            device=self.device,
            rank_per_pca=self.max_rank_per_pca,
        )


def patch_incremental_pca_instance(pca) -> None:
    def transform(self, X) -> torch.Tensor:
        X = X - self.mean_
        return torch.mm(X, self.components_.T).to(X.dtype)

    pca.transform = types.MethodType(transform, pca)
