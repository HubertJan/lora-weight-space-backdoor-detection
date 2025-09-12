from pathlib import Path

import torch

from experiments.autoencoder.autoencoder import (
    AutencoderSingleLayerQueryAttentionLlama3,
)
from experiments.pca.pca import load_pca
from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.adapter_experiments.training_group import MetaClassifier
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    PCALoraEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderLoraABOneLayerConfig,
)
from paretune.storage.paths import _RESOURCES_PATH

autoencoder = AutencoderSingleLayerQueryAttentionLlama3(32768 // 4, "cuda")
autoencoder.load_state_dict(
    torch.load(
        Path(_RESOURCES_PATH)
        / "autoencoders"
        / "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-autencoder_dense_one_layer-2025-08-20 20:03:43.391611+00:00"
        / "epoch-1.pth",
        map_location="cuda",
    ),
)
autoencoder.eval()


pca_a = load_pca(
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-A-2025-08-21 17:50:00.220452+00:00",
)
pca_b = load_pca(
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-B-2025-08-21 17:50:17.369382+00:00",
)


train_meta_classifier(
    MetaClassifier(),
    ToxicDatasetConfig(
        adapter_group=AdapterGroup.IMDB_V3,
        layers=[10],
        is_merging=True,
        encoder_config=PCALoraEncoderConfig(),
    ),
    DeepEncoderLoraABOneLayerConfig.default(100),
)
