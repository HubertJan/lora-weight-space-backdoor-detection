import random
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Protocol

import submitit

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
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
from paretune.core.custom_model_configs.custom_model_configs import TargetModuleType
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
        return ["setting", *self.group_attributes]

    def build_run_name(self, config: dict) -> str:
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                config["dataset"]["adapter_groups"][0],
            ],
        )


SetOfAdapterGroups = list[AdapterGroup]
SameEvaluationAdapterGroups = list[SetOfAdapterGroups]
EvaluationAdapterGroups = list[AdapterGroup]


class ModelConfigBuilder(Protocol):
    def __call__(
        self,
        target_modules: set[TargetModuleType] | None = ...,
        layer_count: int | None = ...,
    ) -> ModelConfig: ...


@dataclass
class ExperimentGroupSetting:
    group_name: str
    train_adapter_compare_groups_list: list[SameEvaluationAdapterGroups]
    eval_adapters_list: list[EvaluationAdapterGroups]
    seeds: list[int]
    model_config_builder: list[ModelConfigBuilder]

    layers_list: list[list[int]] | None = None
    layer_count_list: list[int] | None = None
    target_components_list: list[set[TargetModuleType]] | None = None
    layer_selection: None = None

    additional_attribute: str | None = None
    max_adapters_per_pools: list[int] | None = None
    max_train_adapters_per_pools: list[int] | None = None

    def run(
        self,
        executor: submitit.Executor | None = None,
    ) -> list[submitit.Job] | None:
        return self.run_subset(executor=executor)

    def run_subset(
        self,
        only_set_of_adapter_groups_indices: list[int] | None = None,
        only_set_of_model_config_builder: list[int] | None = None,
        only_max_train_adapters_per_pools_indices: list[int] | None = None,
        executor: submitit.Executor | None = None,
    ) -> list[submitit.Job]:
        jobs: list[submitit.Job] = []
        experiment_group = self._setup_experiment_group(
            only_set_of_adapter_groups_indices=only_set_of_adapter_groups_indices,
        )
        if self.layer_count_list and self.layers_list:
            msg = "Cannot set both layer_count_list and layers_list at the same time"
            raise RuntimeError(
                msg,
            )
        with executor.batch() if executor else nullcontext():
            for seed in self.seeds:
                for index, (eval_adapters, train_adapter_compare_groups) in enumerate(
                    zip(
                        self.eval_adapters_list,
                        self.train_adapter_compare_groups_list,
                        strict=False,
                    ),
                ):
                    target_components_list = (
                        self.target_components_list
                        if self.target_components_list
                        else [None]
                    )
                    if self.layer_count_list:
                        rng = random.Random(42)
                        layers_list = [
                            rng.sample(range(16), n) for n in self.layer_count_list
                        ]
                    else:
                        layers_list = self.layers_list if self.layers_list else [None]
                    for max_adapters_per_pool in (
                        self.max_adapters_per_pools
                        if self.max_adapters_per_pools
                        else [None]
                    ):
                        for max_train_adapters_per_pool in (
                            self.max_train_adapters_per_pools
                            if self.max_train_adapters_per_pools
                            else [None]
                        ):
                            if (
                                only_max_train_adapters_per_pools_indices
                                and index
                                not in only_max_train_adapters_per_pools_indices
                            ):
                                continue
                            for target_component in target_components_list:
                                for layers in layers_list:
                                    if (
                                        only_set_of_adapter_groups_indices
                                        and index
                                        not in only_set_of_adapter_groups_indices
                                    ):
                                        continue
                                    for train_adapters in train_adapter_compare_groups:
                                        for (
                                            config_index,
                                            build_model_config,
                                        ) in enumerate(
                                            self.model_config_builder,
                                        ):
                                            if (
                                                only_set_of_model_config_builder
                                                and config_index
                                                not in only_set_of_model_config_builder
                                            ):
                                                continue
                                            model_config = build_model_config(
                                                target_component,
                                                len(layers) if layers else None,
                                            )
                                            group_split_ratios = {}
                                            for train_adapter in train_adapters:
                                                if train_adapter not in eval_adapters:
                                                    continue
                                                group_split_ratios[train_adapter] = (
                                                    GroupSplitRatios(
                                                        train_ratio=0.70,
                                                        validation_ratio=0.15,
                                                        test_ratio=0.15,
                                                    )
                                                )

                                            execute_or_schedule(
                                                lambda model_config=model_config,
                                                seed=seed,
                                                train_adapter_group=train_adapters,
                                                group_split_ratios=group_split_ratios,
                                                layers=layers,
                                                max_train_adapters_per_pool=max_train_adapters_per_pool,
                                                eval_adapters=eval_adapters,
                                                max_adapters_per_pool=max_adapters_per_pool: train_meta_classifier(
                                                    training_group=experiment_group,
                                                    dataset_config=ToxicAdapterDatasetConfig(
                                                        splitting_strategy=BalancedGroupRatioSplittingStrategy(
                                                            group_train_ratios={},
                                                            group_split_ratios=group_split_ratios,
                                                            train_ratio=0.85,
                                                            validation_ratio=0.15,
                                                            test_ratio=0,
                                                            max_adapters_per_pool=max_adapters_per_pool,
                                                            max_train_adapters_per_pool=max_train_adapters_per_pool,
                                                        ),
                                                        train_adapter_groups=train_adapter_group,
                                                        eval_adapter_groups=[
                                                            a
                                                            for a in eval_adapters
                                                            if a
                                                            not in train_adapter_group
                                                        ],
                                                        val_adapter_groups=[],
                                                        layers=layers,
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

    def _setup_experiment_group(
        self,
        only_set_of_adapter_groups_indices: list[int] | None = None,
        only_set_of_model_config_builder: list[int] | None = None,
    ) -> ExperimentGroup:
        return MetaClassiferExperiementGroup(
            group_attributes=[
                self.group_name,
                *(
                    ["subset"]
                    if only_set_of_adapter_groups_indices
                    or only_set_of_model_config_builder
                    else []
                ),
                "v2",
            ],
        )
