import submitit
import torch
from submitit import Job

from paretune.cluster.submitit_executor import (
    constrain_to_only_a100_80gb_gpu,
    setup_gpu_cluster_executor,
)
from paretune.core.adapter_experiments.dataset_config import DatasetConfig
from paretune.core.adapter_experiments.model_config import ModelConfig
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.storage.naming import create_name, make_file_readble_timestamp
from paretune.storage.paths import get_meta_classifiers_path
from workflows.meta_classifiers.train import train


def run_as_job(
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    executor: submitit.Executor,
) -> Job:
    if not executor:
        executor = setup_gpu_cluster_executor()
    constrain_to_only_a100_80gb_gpu(executor)
    return executor.submit(
        train_meta_classifier,
        dataset_config,
        model_config,
    )


def train_meta_classifier(  # noqa: D417
    training_group: ExperimentGroup,
    dataset_config: DatasetConfig,
    model_config: ModelConfig,
    batch_size: int = 4,
    gradient_accumulation_steps: int = 1,
    number_of_epochs: int = 20,
) -> None:
    """Train a meta classifier with specified dataset and model configurations.

    Args:
        dataset_config: Dataset configuration object.
            Defaults to Llama3ToxicIMDBDatasetConfig.
        model_config: Model configuration object. Defaults to Llama31bModelConfig.

    """
    print("Start training of meta classifier")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    current_timestamp = make_file_readble_timestamp()
    output_dir = get_meta_classifiers_path() / create_name([
        current_timestamp,
        training_group.group_name,
        dataset_config.name,
        model_config.name,
    ])
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create data loaders
    data_loader_config = dataset_config.create_data_loaders(
        batch_size,
    )
    print("Setuped dataset loaders")

    train(
        training_group,
        dataset_config.name,
        model_config.name,
        lambda: model_config.create_model(device),
        data_loader_config.train_loader,
        data_loader_config.val_loaders,
        data_loader_config.eval_loaders,
        data_loader_config.test_loaders,
        device,
        output_dir,
        {
            "experiment_group_name": training_group.group_name,
            "experiment_group_type": training_group.group_type,
            "experiment_group_id": training_group.group_id,
            "model": model_config.to_dict(),
            "dataset": dataset_config.to_dict(),
        },
        gradient_accumulation_steps=gradient_accumulation_steps,
        number_of_epochs=number_of_epochs,
    )
