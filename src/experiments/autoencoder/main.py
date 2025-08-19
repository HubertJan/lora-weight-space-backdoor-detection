from datetime import UTC, datetime
from pathlib import Path

import torch

from experiments.autoencoder.autoencoder import (
    AutencoderSingleLayerQueryAttentionLlama3,
)
from experiments.autoencoder.train import train
from experiments.train_meta_classifier.custom_dataset_configs.llama3 import (
    Llama3LoraABTwitterSentimentOneLayerDatasetConfig,
)
from experiments.train_meta_classifier.dataset_config import (
    DatasetConfig,
)
from paretune.storage.paths import _RESOURCES_PATH

MODEL_NAME = "autencoder_dense_one_layer"


def train_autoencoder(
    dataset_config: DatasetConfig,
) -> None:
    """Train a meta classifier with specified dataset and model configurations.

    Args:
        dataset_config: Dataset configuration object.
            Defaults to Llama3ToxicIMDBDatasetConfig.
        model_config: Model configuration object. Defaults to Llama31bModelConfig.

    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    current_timestamp = datetime.now(tz=UTC)
    output_dir = (
        Path(_RESOURCES_PATH)
        / "autoencoders"
        / f"{dataset_config.name}-{MODEL_NAME}-{current_timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    data_loader_config = dataset_config.create_data_loaders()

    hidden_representation_size = 32768
    train(
        dataset_config.name,
        f"{MODEL_NAME}-{hidden_representation_size!s}",
        lambda: AutencoderSingleLayerQueryAttentionLlama3(
            hidden_representation_size,
            device,
        ),
        data_loader_config.train_loader,
        data_loader_config.val_loaders,
        data_loader_config.test_loaders,
        device,
        output_dir,
    )


# %%
train_autoencoder(Llama3LoraABTwitterSentimentOneLayerDatasetConfig())
