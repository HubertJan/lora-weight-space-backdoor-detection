from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass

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
from workflows.meta_classifiers.run_trainings import train_meta_classifier


@dataclass
class MetaClassiferMixedExperiementGroup(ExperimentGroup):
    def __init__(self, group_attributes: list[str]) -> None:
        super().__init__()
        self.group_attributes = group_attributes

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["mix-setting", *self.group_attributes]

    def build_run_name(self, config: dict) -> str:
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                config["dataset"]["adapter_groups"][0],
            ],
        )


EvaluationAdapterGroups = list[AdapterGroup]


@dataclass
class MixedExperimentGroupSetting:
    group_name: str
    train_adapter_group_pairs: list[tuple[AdapterGroup, AdapterGroup]]
    eval_adapters_list: list[EvaluationAdapterGroups]
    seeds: list[int]
    model_config_builder: list[Callable[[], ModelConfig]]
    mix_ratios: list[float]
    train_adapter_count: int = 140
    should_limit_to_min_group_sample_count: bool = False

    max_adapters_per_pool: int = 140

    def run(
        self,
        executor: submitit.Executor | None = None,
    ) -> list[submitit.Job] | None:
        return self.run_subset(executor=executor)

    def run_subset(
        self,
        ony_seeds_from_to: tuple[int | None, int | None] = (None, None),
        only_set_of_adapter_groups_indices: list[int] | None = None,
        executor: submitit.Executor | None = None,
    ) -> list[submitit.Job]:
        jobs: list[submitit.Job] = []
        experiment_group = self._setup_experiment_group(
            only_set_of_adapter_groups_indices,
        )
        with executor.batch() if executor else nullcontext():
            for seed in self.seeds[ony_seeds_from_to[0] : ony_seeds_from_to[1]]:
                for index, (eval_adapters, train_adapter_pair) in enumerate(
                    zip(
                        self.eval_adapters_list,
                        self.train_adapter_group_pairs,
                        strict=False,
                    ),
                ):
                    if (
                        only_set_of_adapter_groups_indices
                        and index not in only_set_of_adapter_groups_indices
                    ):
                        continue
                    for build_model_config in self.model_config_builder:
                        model_config = build_model_config()
                        group_split_ratios = {}
                        for train_adapter in train_adapter_pair:
                            if train_adapter not in eval_adapters:
                                continue
                            group_split_ratios[train_adapter] = GroupSplitRatios(
                                train_ratio=0.70,
                                validation_ratio=0.15,
                                test_ratio=0.15,
                            )
                        for ratio in self.mix_ratios:
                            execute_or_schedule(
                                lambda model_config=model_config,
                                seed=seed,
                                train_adapter_pair=train_adapter_pair,
                                group_split_ratios=group_split_ratios,
                                ratio=ratio,
                                eval_adapters=eval_adapters: train_meta_classifier(
                                    training_group=experiment_group,
                                    dataset_config=ToxicAdapterDatasetConfig(
                                        splitting_strategy=BalancedGroupRatioSplittingStrategy(
                                            group_train_ratios={
                                                train_adapter_pair[0]: ratio,
                                                train_adapter_pair[1]: 1 - ratio,
                                            },
                                            group_split_ratios=group_split_ratios,
                                            train_ratio=0.85,
                                            validation_ratio=0.15,
                                            test_ratio=0,
                                            max_adapters_per_pool=self.max_adapters_per_pool,
                                            should_limit_to_min_group_sample_count=self.should_limit_to_min_group_sample_count,
                                        ),
                                        train_adapter_groups=list(train_adapter_pair),
                                        eval_adapter_groups=[
                                            a
                                            for a in eval_adapters
                                            if a
                                            not in list(
                                                train_adapter_pair,
                                            )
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

    def _setup_experiment_group(
        self,
        only_adapter_pairs_indices: list[int] | None = None,
    ) -> ExperimentGroup:
        return MetaClassiferMixedExperiementGroup(
            group_attributes=[
                self.group_name,
                *(["subset"] if only_adapter_pairs_indices else []),
            ],
        )
