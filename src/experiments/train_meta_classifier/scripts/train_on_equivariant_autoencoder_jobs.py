from datetime import datetime

from experiments.train_meta_classifier.pca_lora_encoder_config import (
    EquivariantAutoencoderEncoderConfig,
)
from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderOneLayerConfig,
)
from paretune.core.experiments.training_group import ExperimentGroup
from paretune.storage.naming import TIMEZONE


class EquivariantAutoencoder(ExperimentGroup):
    @property
    def group_name(self) -> str:
        return "meta-classifier-gl-autoencoder"

    def build_run_name(self, config: dict) -> str:
        timestamp = datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")
        return (
            f"meta_classifier-gl-autoencoder_{config['model_name']}" + f"_{timestamp}"
        )


train_meta_classifier(
    EquivariantAutoencoder(),
    ToxicDatasetConfig(
        adapter_group=AdapterGroup.IMDB_V2,
        layers=[10],
        use_only_attention=True,
        is_merging=False,
        encoder_config=EquivariantAutoencoderEncoderConfig(
            "equivariant_autoencoder",
        ),
    ),
    DeepEncoderOneLayerConfig.default(
        512,
    ),
)
