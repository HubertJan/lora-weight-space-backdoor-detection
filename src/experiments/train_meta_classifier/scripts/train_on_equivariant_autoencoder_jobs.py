from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    EquivariantAutoencoderEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderOneLayerConfig,
)
from paretune.storage.naming import create_name, make_file_readble_timestamp


class EquivariantAutoencoder(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["gl-autoencoder"]

    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model_name"],
                timestamp,
            ],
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
