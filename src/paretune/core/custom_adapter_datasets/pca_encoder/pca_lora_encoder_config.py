from dataclasses import dataclass
from typing import Any, Self

import torch

from experiments.pca.pca import (
    flatten_composed_lora_dict_weights,
    flatten_lora_dict_weights,
    load_pca,
    pca_transform,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3Layer


@dataclass
class PCALoraEncoderConfig(EncoderConfig):
    a_pca_encoder_name: str
    b_pca_encoder_name: str
    layer_type: str
    top_k_rank: int

    @classmethod
    def query_layer(
        cls,
        a_pca_encoder_name: str,
        b_pca_encoder_name: str,
        top_k_rank: int,
    ) -> Self:
        return cls(
            a_pca_encoder_name,
            b_pca_encoder_name,
            str(Llama3Layer.QUERY_ATTENTION),
            top_k_rank,
        )

    def __post_init__(self) -> None:
        self.pca_a = load_pca(self.a_pca_encoder_name)
        self.pca_b = load_pca(self.b_pca_encoder_name)

    def to_dict(self) -> dict:
        return {
            "dataset_encoder_type": "pca",
            "dataset_encoder_a": self.a_pca_encoder_name,
            "dataset_encoder_b": self.b_pca_encoder_name,
            "dataset_encoder_pca_rank": self.top_k_rank,
            "dataset_encoder_layer_type": self.layer_type,
        }

    def encode(self, sample: Any) -> Any:  # noqa: ANN401
        a, b = flatten_lora_dict_weights(sample[self.layer_type])
        a = pca_transform(
            a,
            self.pca_a,
            self.top_k_rank,
            "cuda",  # type: ignore  # noqa: PGH003
        )
        b = pca_transform(
            b,
            self.pca_b,
            self.top_k_rank,
            "cuda",  # type: ignore  # noqa: PGH003
        )
        return torch.concat([a, b])


@dataclass
class PCAComposedLoraEncoderConfig(EncoderConfig):
    pca_encoder_name: str
    layer_type: str
    top_k_rank: int

    @classmethod
    def query_layer(
        cls,
        pca_encoder_name: str,
        top_k_rank: int,
    ) -> Self:
        return cls(
            pca_encoder_name,
            str(Llama3Layer.QUERY_ATTENTION),
            top_k_rank,
        )

    def __post_init__(self) -> None:
        self.pca = load_pca(self.pca_encoder_name)

    def to_dict(self) -> dict:
        return {
            "dataset_encoder_type": "pca",
            "dataset_encoder_pca": self.pca_encoder_name,
            "dataset_encoder_pca_rank": self.top_k_rank,
            "dataset_encoder_layer_type": self.layer_type,
        }

    def encode(self, sample: Any) -> Any:  # noqa: ANN401
        w = flatten_composed_lora_dict_weights(sample[self.layer_type])
        return pca_transform(
            w,
            self.pca,
            self.top_k_rank,
            "cuda",  # type: ignore  # noqa: PGH003
        )
