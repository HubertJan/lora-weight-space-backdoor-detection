from datetime import datetime
from functools import reduce
from itertools import product

from experiments.train_meta_classifier.classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
)
from experiments.train_meta_classifier.custom_dataset_configs.llama3 import (
    Llama3LoraABImdbV2OneLayerDatasetConfig,
    Llama3LoraABToxicIMDBV3DatasetOneLayerConfig,
    Llama3LoraABTwitterSentimentOneLayerDatasetConfig,
)
from experiments.train_meta_classifier.custom_model_configs import (
    Llama31bEquivariantOneLayerConfig,
    Llama31bLoraABOneLayerQueryAttentionConfig,
)
from experiments.train_meta_classifier.main import train_meta_classifier
from experiments.train_meta_classifier.training_group import TrainingGroup
from paretune.storage.naming import TIMEZONE


class LayersActivation(TrainingGroup):
    @property
    def group_name(self) -> str:
        return "meta-classifier-layers-activation-equivariant"

    def build_training_run_name(self, config: dict) -> str:
        timestamp = datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")
        return (
            f"meta_classifier-model_{config['model_name']}"
            + (
                f"-eq_siz{_int_list_to_str(config['equivariant_layer_sizes'])}"
                if "equivariant_layer_sizes" in config
                else ""
            )
            + (
                f"-hd_siz{_int_list_to_str(config['header_layer_sizes'])}"
                if "header_layer_sizes" in config
                else ""
            )
            + (
                f"-ds_siz{_int_list_to_str(config['dense_layer_sizes'])}"
                if "dense_layer_sizes" in config
                else ""
            )
            + (
                f"-eq_ac_{config['equivariant_layers_activation']}"
                if "equivariant_layers_activation" in config
                else ""
            )
            + f"-_{config['dataset']}"
            + f"-{timestamp}"
        )


def _int_list_to_str(l: list[int]) -> str:
    return reduce(
        lambda x, y: x + "_" + y,
        [str(e) for e in l],
    )


def run_equivariant_benchmark_baseline():
    for equivariant_layer_sizes, header_layer_sizes, activation, dataset in product(
        [[128, 64, 32], [128, 64], [128]],
        [[64]],
        [ActivationFunction.GL_ACTIVATION, ActivationFunction.LEAKY_RELU],
        [
            Llama3LoraABToxicIMDBV3DatasetOneLayerConfig(),
            Llama3LoraABImdbV2OneLayerDatasetConfig(),
            Llama3LoraABTwitterSentimentOneLayerDatasetConfig(),
        ],
    ):
        train_meta_classifier(
            LayersActivation(),
            dataset,
            Llama31bEquivariantOneLayerConfig(
                equivariant_layer_sizes,
                header_layer_sizes,
                activation,
            ),
        )


def run_deep_ab_benchmark_baseline() -> None:
    for dataset in [
        Llama3LoraABToxicIMDBV3DatasetOneLayerConfig(),
        Llama3LoraABImdbV2OneLayerDatasetConfig(),
        Llama3LoraABTwitterSentimentOneLayerDatasetConfig(),
    ]:
        train_meta_classifier(
            LayersActivation(),
            dataset,
            Llama31bLoraABOneLayerQueryAttentionConfig(),
        )
