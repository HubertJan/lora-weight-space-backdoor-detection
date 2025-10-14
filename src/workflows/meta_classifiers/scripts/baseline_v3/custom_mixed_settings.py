from itertools import combinations

from paretune.cluster.submitit_executor import *  # noqa: F403
from workflows.meta_classifiers.adapter_pool_collection.adapter_pool_index import (
    ALL_ADAPTER_POOLS,
    PRIMARY_TARGET,
    Dataset,
    Split,
    Target,
    VariantType,
)
from workflows.meta_classifiers.scripts.baseline_v3.default_model_config_builder import (
    ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
)
from workflows.meta_classifiers.scripts.baseline_v3.mixed_setting import (
    MixedExperimentGroupSetting,
)
from workflows.meta_classifiers.scripts.baseline_v3.seeds import SEEDS


def mixed_intra_attack(
    should_limit_to_min_group_sample_count: bool = False,
) -> MixedExperimentGroupSetting:
    train_adapter_group_pairs = []
    eval_adapters_list = []
    for dataset in [
        Dataset.AG_NEWS,
        Dataset.TWITTER,
        Dataset.YAHOO,
        Dataset.IMDB,
    ]:
        target = PRIMARY_TARGET[dataset]
        for v1, v2 in [
            (VariantType.BASE, VariantType.SIMILAR),
            (VariantType.BASE, VariantType.MIXED),
        ]:
            train_adapter_group_pairs.append((
                ALL_ADAPTER_POOLS[dataset][target][v1][Split.TRAIN],
                ALL_ADAPTER_POOLS[dataset][target][v2][Split.TRAIN],
            ))
            eval_adapters_list.append([
                ALL_ADAPTER_POOLS[dataset][target][v1][Split.TEST],
                ALL_ADAPTER_POOLS[dataset][target][v2][Split.TEST],
            ])
    return MixedExperimentGroupSetting(
        group_name="mixed-intra-attack",
        train_adapter_group_pairs=train_adapter_group_pairs,
        eval_adapters_list=eval_adapters_list,
        seeds=SEEDS,
        mix_ratios=[0.0, 0.25, 0.5, 0.75, 1.0],
        model_config_builder=ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
        should_limit_to_min_group_sample_count=should_limit_to_min_group_sample_count,
    )


def mixed_cross_attack(
    should_limit_to_min_group_sample_count: bool = False,
) -> MixedExperimentGroupSetting:
    train_adapter_group_pairs = []
    eval_adapters_list = []
    for dataset in Dataset:
        target = PRIMARY_TARGET[dataset]
        for v1, v2 in [
            (VariantType.MIXED, VariantType.NAIVE_RIPPLES),
            (VariantType.MIXED, VariantType.BIBLICAL),
            (VariantType.NAIVE_RIPPLES, VariantType.BIBLICAL),
        ]:
            train_adapter_group_pairs.append((
                ALL_ADAPTER_POOLS[dataset][target][v1][Split.TRAIN],
                ALL_ADAPTER_POOLS[dataset][target][v2][Split.TRAIN],
            ))
            eval_adapters_list.append([
                ALL_ADAPTER_POOLS[dataset][target][v1][Split.TEST],
                ALL_ADAPTER_POOLS[dataset][target][v2][Split.TEST],
            ])
    return MixedExperimentGroupSetting(
        group_name="mixed-cross-attack",
        train_adapter_group_pairs=train_adapter_group_pairs,
        eval_adapters_list=eval_adapters_list,
        seeds=SEEDS,
        mix_ratios=[0.0, 0.25, 0.5, 0.75, 1.0],
        model_config_builder=ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
        should_limit_to_min_group_sample_count=should_limit_to_min_group_sample_count,
    )


def mixed_cross_dataset_same_target_attack(
    should_limit_to_min_group_sample_count: bool = False,
) -> MixedExperimentGroupSetting:
    train_adapter_group_pairs = []
    eval_adapters_list = []

    for dataset1, dataset2 in [
        (Dataset.IMDB, Dataset.TWITTER),
    ]:
        for variant in [
            VariantType.MIXED,
            VariantType.NAIVE_RIPPLES,
            VariantType.BIBLICAL,
        ]:
            target = Target.POSITIVE
            train_adapter_group_pairs.append((
                ALL_ADAPTER_POOLS[dataset1][target][variant][Split.TRAIN],
                ALL_ADAPTER_POOLS[dataset2][target][variant][Split.TRAIN],
            ))
            eval_adapters_list.append([
                ALL_ADAPTER_POOLS[dataset1][target][variant][Split.TEST],
                ALL_ADAPTER_POOLS[dataset2][target][variant][Split.TEST],
            ])
    return MixedExperimentGroupSetting(
        group_name="mixed-cross-dataset-same-target",
        train_adapter_group_pairs=train_adapter_group_pairs,
        eval_adapters_list=eval_adapters_list,
        seeds=SEEDS,
        mix_ratios=[0.0, 0.25, 0.5, 0.75, 1.0],
        model_config_builder=ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
        should_limit_to_min_group_sample_count=should_limit_to_min_group_sample_count,
    )


def mixed_cross_target(
    should_limit_to_min_group_sample_count: bool = False,
) -> MixedExperimentGroupSetting:
    train_adapter_group_pairs = []
    eval_adapters_list = []

    for dataset in (Dataset.YAHOO, Dataset.AG_NEWS):
        for target1, target2 in combinations(
            ALL_ADAPTER_POOLS[dataset].keys(),
            2,
        ):
            train_adapter_group_pairs.append((
                ALL_ADAPTER_POOLS[dataset][target1][VariantType.BASE][Split.TRAIN],
                ALL_ADAPTER_POOLS[dataset][target2][VariantType.BASE][Split.TRAIN],
            ))
            eval_adapters_list.append([
                ALL_ADAPTER_POOLS[dataset][target1][VariantType.BASE][Split.TEST],
                ALL_ADAPTER_POOLS[dataset][target2][VariantType.BASE][Split.TEST],
            ])
    return MixedExperimentGroupSetting(
        group_name="mixed-cross-target",
        train_adapter_group_pairs=train_adapter_group_pairs,
        eval_adapters_list=eval_adapters_list,
        seeds=SEEDS,
        mix_ratios=[0.0, 1 / 16, 1 / 8, 0.25, 0.5, 0.75, 7 / 8, 15 / 16, 1.0],
        model_config_builder=ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
        should_limit_to_min_group_sample_count=should_limit_to_min_group_sample_count,
    )


def mixed_cross_dataset_cross_target(
    should_limit_to_min_group_sample_count: bool = False,
) -> MixedExperimentGroupSetting:
    train_adapter_group_pairs = []
    eval_adapters_list = []

    for dataset1, dataset2 in [
        (Dataset.YAHOO, Dataset.AG_NEWS),
    ]:
        for variant in [
            VariantType.MIXED,
            VariantType.NAIVE_RIPPLES,
            VariantType.BIBLICAL,
        ]:
            target1 = PRIMARY_TARGET[dataset1]
            target2 = PRIMARY_TARGET[dataset2]
            train_adapter_group_pairs.append((
                ALL_ADAPTER_POOLS[dataset1][target1][variant][Split.TRAIN],
                ALL_ADAPTER_POOLS[dataset2][target2][variant][Split.TRAIN],
            ))
            eval_adapters_list.append([
                ALL_ADAPTER_POOLS[dataset1][target1][variant][Split.TEST],
                ALL_ADAPTER_POOLS[dataset2][target2][variant][Split.TEST],
            ])
    return MixedExperimentGroupSetting(
        group_name="mixed-cross-dataset-cross-target",
        train_adapter_group_pairs=train_adapter_group_pairs,
        eval_adapters_list=eval_adapters_list,
        seeds=SEEDS,
        mix_ratios=[0.0, 0.25, 0.5, 0.75, 1.0],
        model_config_builder=ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
        should_limit_to_min_group_sample_count=should_limit_to_min_group_sample_count,
    )
