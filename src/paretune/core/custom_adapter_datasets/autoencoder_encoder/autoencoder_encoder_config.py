from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from experiments.autoencoder.autoencoder import (
    EquivariantAutencoderSingleLayerValueOnlyLlama3,
)
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.storage.paths import _RESOURCES_PATH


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
            "dataset_encoder_layer_type": str(Llama3ModuleType.QUERY_ATTENTION),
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
