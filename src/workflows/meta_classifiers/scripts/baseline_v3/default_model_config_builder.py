from collections.abc import Callable

from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.adapter_experiments.model_config import ModelConfig
from paretune.core.custom_model_configs.custom_model_configs import (
    LinearLlama31bLoraABConfig,
    Llama31bDeepFlexibleConfig,
    Llama31bEquivariantFlexibleConfig,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    ALL_ATTENTION_MODULE_TYPES,
    ALL_MLP_MODULE_TYPES,
)

DEFAULT_MODEL_CONFIG_BUILDER: list[Callable[[], ModelConfig]] = [
    lambda: Llama31bEquivariantFlexibleConfig.standard_sizes(
        {
            *ALL_ATTENTION_MODULE_TYPES,
            *ALL_MLP_MODULE_TYPES,
        },
        equivariant_layers_activation=ActivationFunction.GL_ACTIVATION,
        llm_layer_count=16,
    ),
    lambda: Llama31bDeepFlexibleConfig(
        [188],
        [62],
        {
            *ALL_ATTENTION_MODULE_TYPES,
            *ALL_MLP_MODULE_TYPES,
        },
        llm_layer_count=16,
    ),
    lambda: LinearLlama31bLoraABConfig(
        {
            *ALL_ATTENTION_MODULE_TYPES,
            *ALL_MLP_MODULE_TYPES,
        },
        llm_layer_count=16,
    ),
]

ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER: list[Callable[[], ModelConfig]] = [
    lambda: Llama31bEquivariantFlexibleConfig.standard_sizes(
        {
            *ALL_ATTENTION_MODULE_TYPES,
            *ALL_MLP_MODULE_TYPES,
        },
        equivariant_layers_activation=ActivationFunction.GL_ACTIVATION,
        llm_layer_count=16,
    ),
]
