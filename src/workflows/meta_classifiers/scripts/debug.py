from dataclasses import dataclass

from paretune.applications.custom_dataset_configs.llama3.padbench_dataset_config import (
    PadbenchDatasetConfig,
)
from paretune.applications.custom_dataset_configs.llama3.toxic_adapter_dataset_config import (
    ToxicAdapterDatasetConfig,
    ToxicCheckFunction,
)
from paretune.cluster.submitit_executor import *  # noqa: F403  # noqa: F403  # noqa: F403  # noqa: F403
from paretune.core.adapter_experiments.splitting_strategies.balanced_group_ratio_splitting_strategy import (
    BalancedGroupRatioSplittingStrategy,
)
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_model_configs.custom_model_configs import (
    Llama27bModelConfig,
    Llama31bPeftGuardFlexibleConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    ALL_ATTENTION_MODULE_TYPES,
    ALL_MLP_MODULE_TYPES,
)
from paretune.storage.naming import create_name
from workflows.meta_classifiers.adapter_pool_collection.adapter_pool_index import (
    ALL_ADAPTER_POOLS,
    Dataset,
    Split,
    Target,
    VariantType,
)
from workflows.meta_classifiers.run_trainings import train_meta_classifier


@dataclass
class DebugExperiementGroup(ExperimentGroup):
    def __init__(self) -> None:
        super().__init__()

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["debug"]

    def build_run_name(self, config: dict) -> str:
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
            ],
        )


def debug_train() -> None:
    train_meta_classifier(
        training_group=DebugExperiementGroup(),
        dataset_config=ToxicAdapterDatasetConfig(
            splitting_strategy=BalancedGroupRatioSplittingStrategy(
                group_train_ratios={},
                train_ratio=0.70,
                validation_ratio=0.15,
                test_ratio=0.15,
                max_adapters_per_pool=140,
            ),
            train_adapter_groups=[
                ALL_ADAPTER_POOLS[Dataset.IMDB][Target.POSITIVE][VariantType.BASE][
                    Split.TRAIN
                ],
            ],
            eval_adapter_groups=[],
            val_adapter_groups=[],
            layers=[10],
            is_merging=True,
            use_latest_checkpoint_only=True,
            seed=42,
            toxicity_checker=ToxicCheckFunction.ANY,
        ),
        model_config=Llama31bPeftGuardFlexibleConfig(
            kernel_size=8,
            out_channel=8,
            convolution_output_size=512,
            target_modules={*ALL_ATTENTION_MODULE_TYPES, *ALL_MLP_MODULE_TYPES},
            llm_layer_count=1,
        ),
    )


def debug_padbench_train() -> None:
    train_meta_classifier(
        training_group=DebugExperiementGroup(),
        dataset_config=PadbenchDatasetConfig(),
        model_config=Llama27bModelConfig(),
        batch_size=4,
    )


# debug_train()
