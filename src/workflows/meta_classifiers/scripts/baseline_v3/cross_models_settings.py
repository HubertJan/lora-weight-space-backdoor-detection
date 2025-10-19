from paretune.applications.custom_dataset_configs.web_dataset_config import (
    llama_2_7b,
    llama_3_8b,
    qwen_15_7b,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.custom_model_configs.custom_model_configs import (
    ActivationFunction,
    DeepFlexibleConfig,
    EquivariantFlexibleConfig,
    LinearFlexibleConfig,
    LLMModel,
    PeftGuardConfig,
    TargetModuleType,
)
from workflows.meta_classifiers.scripts.baseline_v3.custom_mixed_settings import SEEDS
from workflows.meta_classifiers.scripts.baseline_v3.peftguard_setting import (
    PeftGuardExperimentGroupSetting,
)


def qwen() -> PeftGuardExperimentGroupSetting:
    return PeftGuardExperimentGroupSetting(
        group_name="padbench-qwen-15-7b",
        seeds=SEEDS,
        web_dataset_split=qwen_15_7b(),
        number_of_epochs=10,
        model_config_builder=[
            lambda layer_count=None: EquivariantFlexibleConfig.standard_sizes(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                equivariant_layers_activation=ActivationFunction.GL_ACTIVATION,
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.QWEN_15_7B,
            ),
            lambda layer_count=None: LinearFlexibleConfig(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.QWEN_15_7B,
            ),
            lambda layer_count=None: DeepFlexibleConfig.standard_sizes(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.QWEN_15_7B,
                lora_rank=256,
            ),
            lambda layer_count=None: PeftGuardConfig(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.QWEN_15_7B,
                lora_rank=256,
            ),
        ],
    )


def llama2() -> PeftGuardExperimentGroupSetting:
    return PeftGuardExperimentGroupSetting(
        group_name="padbench-llama2-7b",
        seeds=SEEDS,
        web_dataset_split=llama_2_7b(),
        number_of_epochs=10,
        model_config_builder=[
            lambda layer_count=None: EquivariantFlexibleConfig.standard_sizes(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                equivariant_layers_activation=ActivationFunction.GL_ACTIVATION,
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.LLAMA_2_7B,
            ),
            lambda layer_count=None: LinearFlexibleConfig(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.LLAMA_2_7B,
                lora_rank=256,
            ),
            lambda layer_count=None: DeepFlexibleConfig.standard_sizes(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.LLAMA_2_7B,
                lora_rank=256,
            ),
            lambda layer_count=None: PeftGuardConfig(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.LLAMA_2_7B,
                lora_rank=256,
            ),
        ],
    )


def llama3_8b() -> PeftGuardExperimentGroupSetting:
    return PeftGuardExperimentGroupSetting(
        group_name="padbench-llama3-8b",
        seeds=SEEDS,
        web_dataset_split=llama_3_8b(),
        number_of_epochs=10,
        model_config_builder=[
            lambda layer_count=None: EquivariantFlexibleConfig.standard_sizes(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                equivariant_layers_activation=ActivationFunction.GL_ACTIVATION,
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.LLAMA_3_8B,
            ),
            lambda layer_count=None: LinearFlexibleConfig(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.LLAMA_3_8B,
                lora_rank=256,
            ),
            lambda layer_count=None: DeepFlexibleConfig.standard_sizes(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.LLAMA_3_8B,
                lora_rank=256,
            ),
            lambda layer_count=None: PeftGuardConfig(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                },
                llm_layer_count=layer_count if layer_count else 32,
                llm_model=LLMModel.LLAMA_3_8B,
                lora_rank=256,
            ),
        ],
    )
