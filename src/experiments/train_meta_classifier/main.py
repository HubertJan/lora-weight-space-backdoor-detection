from datetime import UTC, datetime
from pathlib import Path

import torch
from submitit import Job

from experiments.train_meta_classifier.dataset_config import (
    DatasetConfig,
)
from experiments.train_meta_classifier.model_config import ModelConfig
from experiments.train_meta_classifier.train import train
from paretune.cluster.submitit_executor import (
    constrain_to_only_a100_80gb_gpu,
    setup_gpu_clustor_executor,
)
from paretune.storage.paths import _RESOURCES_PATH


def run_as_job(
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
) -> Job:
    executor = setup_gpu_clustor_executor()
    constrain_to_only_a100_80gb_gpu(executor)
    return executor.submit(
        train_meta_classifier,
        dataset_config,
        model_config,
    )


def train_meta_classifier(
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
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
        _get_meta_classifiers_path()
        / f"{dataset_config.get_name()}-{model_config.get_name()}-{current_timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create data loaders
    data_loader_config = dataset_config.create_data_loaders()

    # Train the model
    train(
        data_loader_config.dataset_name,
        model_config.get_name(),
        lambda: model_config.create_model(device),
        data_loader_config.train_loader,
        data_loader_config.val_loaders,
        data_loader_config.test_loaders,
        device,
        output_dir,
    )


# TODO: Should be part of paretune library
def _get_meta_classifiers_path() -> Path:
    return Path(_RESOURCES_PATH) / "meta_classifiers"
