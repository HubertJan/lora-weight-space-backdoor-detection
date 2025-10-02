from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.training_jobs import LayersActivation
from paretune.applications import custom_dataset_configs
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup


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
