from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.custom_model_configs.custom_model_configs import (
    LinearLlama31bLoraABConfig,
    Llama31bDeepFlexibleConfig,
    Llama31bEquivariantFlexibleConfig,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
)
from paretune.core.meta_classifiers.target_module_type import (
    ALL_ATTENTION_MODULE_TYPES,
    ALL_MLP_MODULE_TYPES,
)
from workflows.meta_classifiers.scripts.baseline_v3.setting import ModelConfigBuilder

DEFAULT_MODEL_CONFIG_BUILDER: list[ModelConfigBuilder] = [
    lambda target_modules=None,
    layer_count=None: Llama31bEquivariantFlexibleConfig.standard_sizes(
        target_modules
        if target_modules
        else {
            *ALL_ATTENTION_MODULE_TYPES,
            *ALL_MLP_MODULE_TYPES,
        },
        equivariant_layers_activation=ActivationFunction.GL_ACTIVATION,
        llm_layer_count=layer_count if layer_count else 16,
    ),
    lambda target_modules=None, layer_count=None: Llama31bDeepFlexibleConfig(
        [188],
        [62],
        target_modules
        if target_modules
        else {
            *ALL_ATTENTION_MODULE_TYPES,
            *ALL_MLP_MODULE_TYPES,
        },
        llm_layer_count=layer_count if layer_count else 16,
    ),
    lambda target_modules=None, layer_count=None: LinearLlama31bLoraABConfig(
        target_modules
        if target_modules
        else {
            *ALL_ATTENTION_MODULE_TYPES,
            *ALL_MLP_MODULE_TYPES,
        },
        llm_layer_count=layer_count if layer_count else 16,
    ),
]

ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER: list[ModelConfigBuilder] = [
    lambda target_modules=None,
    layer_count=None: Llama31bEquivariantFlexibleConfig.standard_sizes(
        target_modules
        if target_modules
        else {
            *ALL_ATTENTION_MODULE_TYPES,
            *ALL_MLP_MODULE_TYPES,
        },
        equivariant_layers_activation=ActivationFunction.GL_ACTIVATION,
        llm_layer_count=layer_count if layer_count else 16,
    ),
]
