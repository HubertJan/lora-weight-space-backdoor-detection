from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

import submitit

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroupType,
)
from paretune.applications.custom_dataset_configs.llama3.toxic_adapter_dataset_config import (
    ToxicAdapterDatasetConfig,
    ToxicCheckFunction,
)
from paretune.cluster.schedule_or_run import execute_or_schedule
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.adapter_experiments.model_config import ModelConfig
from paretune.core.adapter_experiments.splitting_strategies.balanced_group_ratio_splitting_strategy import (
    BalancedGroupRatioSplittingStrategy,
    GroupSplitRatios,
)
from paretune.core.adapter_experiments.training_group import (
    ExperimentGroup,
    create_name,
)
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
from workflows.meta_classifiers.run_trainings import train_meta_classifier


@dataclass
class MetaClassiferExperiementGroup(ExperimentGroup):
    def __init__(self, group_attributes: list[str]) -> None:
        super().__init__()
        self.group_attributes = group_attributes

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return [*self.group_attributes]

    def build_run_name(self, config: dict) -> str:
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                config["dataset"]["adapter_groups"][0],
            ],
        )


@dataclass
class ExperimentGroupSetting:
    group_name: str
    train_adapter_compare_groups_list: list[list[list[AdapterGroupType]]]
    eval_adapters_list: list[list[AdapterGroupType]]
    seeds: list[int]
    model_config_builder: list[Callable[[], ModelConfig]]

    layer_selection: None
    model_selection: None
    additional_attribute: str | None = None

    def __post_init__(self) -> None:
        self.experiment_group = MetaClassiferExperiementGroup([
            self.group_name,
            *([self.additional_attribute] if self.additional_attribute else []),
        ])

    def run(
        self,
        executor: submitit.Executor | None = None,
    ) -> list[submitit.Job] | None:
        jobs: list[submitit.Job] = []

        with executor.batch() if executor else nullcontext():
            for seed in self.seeds:
                for eval_adapters, train_adapter_compare_groups in zip(
                    self.eval_adapters_list,
                    self.train_adapter_compare_groups_list,
                    strict=False,
                ):
                    for train_adapters in train_adapter_compare_groups:
                        for build_model_config in self.model_config_builder:
                            model_config = build_model_config()
                            group_split_ratios = {}
                            for train_adapter in train_adapters:
                                if train_adapter not in eval_adapters:
                                    continue
                                group_split_ratios[train_adapter] = GroupSplitRatios(
                                    train_ratio=0.70,
                                    validation_ratio=0.15,
                                    test_ratio=0.15,
                                )

                            execute_or_schedule(
                                lambda model_config=model_config,
                                seed=seed,
                                train_adapter_group=train_adapters,
                                group_split_ratios=group_split_ratios,
                                eval_adapters=eval_adapters: train_meta_classifier(
                                    training_group=self.experiment_group,
                                    dataset_config=ToxicAdapterDatasetConfig(
                                        splitting_strategy=BalancedGroupRatioSplittingStrategy(
                                            group_train_ratios={},
                                            group_split_ratios=group_split_ratios,
                                            train_ratio=0.85,
                                            validation_ratio=0.15,
                                            test_ratio=0,
                                        ),
                                        train_adapter_groups=train_adapter_group,
                                        eval_adapter_groups=[
                                            a
                                            for a in eval_adapters
                                            if a not in train_adapter_group
                                        ],
                                        val_adapter_groups=[],
                                        layers=list(range(16)),
                                        is_merging=False,
                                        use_latest_checkpoint_only=True,
                                        seed=seed,
                                        toxicity_checker=ToxicCheckFunction.ANY,
                                    ),
                                    model_config=model_config,
                                ),
                                jobs,
                                executor,
                            )

        return jobs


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
