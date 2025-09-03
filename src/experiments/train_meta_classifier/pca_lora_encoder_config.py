from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import torch

from experiments.autoencoder.autoencoder import (
    EquivariantAutencoderSingleLayerValueOnlyLlama3,
)
from experiments.pca.pca import (
    flatten_composed_lora_dict_weights,
    flatten_lora_dict_weights,
    load_pca,
    pca_transform,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3Layer
from paretune.storage.paths import _RESOURCES_PATH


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


@dataclass
class EquivariantAutoencoderEncoderConfig(EncoderConfig):
    autoencoder_name: str

    def __post_init__(self) -> None:
        self.model = EquivariantAutencoderSingleLayerValueOnlyLlama3(
            "cuda",
        )
        load_autoencoder_weights(
            self.model,
            "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-autencoder_dense_one_layer-2025-08-24 20:18:18.554906+00:00",
            "cuda",
        )

    def to_dict(self) -> dict:
        return {
            "dataset_encoder_type": "autoencoder",
            "dataset_encoder_name": "equivariant_autoencoder_imdbv2",
            "dataset_encoder_layer_type": str(Llama3Layer.QUERY_ATTENTION),
        }

    def encode(self, sample: Any) -> Any:  # noqa: ANN401
        return self.model.encode(sample)


def load_autoencoder_weights(
    model: torch.nn.Module,
    autoencoder_name: str,
    device: str,
    file_name: str = "best-model.pth",
) -> None:
    model.load_state_dict(
        torch.load(
            Path(_RESOURCES_PATH) / "autoencoders" / autoencoder_name / file_name,
            map_location=device,
        ),
    )
