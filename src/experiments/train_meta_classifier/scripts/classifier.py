from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_model_configs.custom_model_configs import (
    Llama31bLoraABOneLayerQueryAttentionConfig,
)
from paretune.core.experiments.training_group import MetaClassifier

train_meta_classifier(
    MetaClassifier(),
    ToxicDatasetConfig(
        adapter_group=AdapterGroup.IMDB_V3,
        layers=[10],
        is_merging=True,
    ),
    Llama31bLoraABOneLayerQueryAttentionConfig(),
)
