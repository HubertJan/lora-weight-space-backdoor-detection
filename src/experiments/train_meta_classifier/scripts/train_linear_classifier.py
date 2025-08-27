import torch

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.training_jobs import LayersActivation
from paretune.applications import custom_dataset_configs
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.core.experiments.model_config import ModelConfig
from paretune.core.meta_classifiers import standard_classifiers


class LinearLlama31bLoraABOneLayerQueryAttentionConfig(ModelConfig):
    """Configuration for LLAMA3 1B dense model."""

    @property
    def name(self) -> str:
        return "linear_llama3_ab_1b_1_layer"

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.llama3_1b.LinearClassifierLoraABOneLayerOnlyQueryAttention(
            device,
        )


def train_linear() -> None:
    train_meta_classifier(
        LayersActivation(),
        custom_dataset_configs.llama3.ToxicDatasetConfig(
            AdapterGroup.IMDB_V3,
            [10],
            is_merging=False,
        ),
        LinearLlama31bLoraABOneLayerQueryAttentionConfig(),
    )


if __name__ == "__main__":
    train_linear()
