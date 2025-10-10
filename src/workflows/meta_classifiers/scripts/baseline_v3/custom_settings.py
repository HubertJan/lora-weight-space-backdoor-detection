from itertools import product
from typing import TypeVar

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from workflows.meta_classifiers.adapter_pool_collection.adapter_pool_index import (
    ALL_ADAPTER_POOLS,
    Dataset,
    Split,
    Target,
    VariantType,
)
from workflows.meta_classifiers.scripts.baseline_v3.default_model_config_builder import (
    DEFAULT_MODEL_CONFIG_BUILDER,
)
from workflows.meta_classifiers.scripts.baseline_v3.one_vs_rest_combinations import (
    create_one_vs_rest_combinations,
)
from workflows.meta_classifiers.scripts.baseline_v3.seeds import SEEDS
from workflows.meta_classifiers.scripts.baseline_v3.setting import (
    ExperimentGroupSetting,
)


def base_pool_setting() -> ExperimentGroupSetting:
    train_adapter_groups = []
    eval_adapter_groups = []

    for targets in ALL_ADAPTER_POOLS.values():
        target = next(iter(targets.keys()))
        for variant, splits in targets[target].items():
            if variant in [
                VariantType.BASE,
                VariantType.NAIVE_RIPPLES,
                VariantType.BIBLICAL,
            ]:
                train_adapter_groups.append(splits[Split.TRAIN])
                eval_adapter_groups.append(splits[Split.TEST])

    return ExperimentGroupSetting(
        group_name="baseline",
        train_adapter_compare_groups_list=[
            [[train_pool]] for train_pool in train_adapter_groups
        ],
        eval_adapters_list=[[test_pool] for test_pool in eval_adapter_groups],
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )


def intra_attack_setting() -> ExperimentGroupSetting:
    train_adapter_groups, eval_adapter_groups = split_adapter_groups_one_vs_rest(
        ALL_ADAPTER_POOLS,
        [VariantType.BASE, VariantType.SIMILAR, VariantType.MIXED],
    )

    return ExperimentGroupSetting(
        group_name="intra-attack",
        train_adapter_compare_groups_list=train_adapter_groups,
        eval_adapters_list=eval_adapter_groups,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )


def cross_attack_setting() -> ExperimentGroupSetting:
    train_adapter_groups, eval_adapter_groups = split_adapter_groups_one_vs_rest(
        ALL_ADAPTER_POOLS,
        [VariantType.MIXED, VariantType.NAIVE_RIPPLES, VariantType.BIBLICAL],
    )

    return ExperimentGroupSetting(
        group_name="cross-attack",
        train_adapter_compare_groups_list=train_adapter_groups,
        eval_adapters_list=eval_adapter_groups,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )


def cross_dataset_same_target_setting() -> ExperimentGroupSetting:
    pools_per_attack_sets: dict[VariantType, set[AdapterGroup]] = {}

    for targets in ALL_ADAPTER_POOLS.values():
        target = next(iter(targets.keys()))
        if target not in [Target.POSITIVE]:
            continue
        for variant, splits in targets[target].items():
            if variant in [
                VariantType.BASE,
                VariantType.MIXED,
                VariantType.NAIVE_RIPPLES,
                VariantType.BIBLICAL,
            ]:
                pool = pools_per_attack_sets.get(variant, set())
                pool.add(splits[Split.TRAIN])
                pools_per_attack_sets[variant] = pool

    pools_per_attack = {
        k: [[pool] for pool in v]
        for k, v in pools_per_attack_sets.items()
        if len(v) > 1
    }

    combinations_per_dataset = [
        create_one_vs_rest_combinations(*adapter_group_set)
        for adapter_group_set in pools_per_attack.values()
    ]

    # Step 3: Separate train and eval groups
    train_adapter_groups = [
        [train_set for train_set, _ in combinations]
        for combinations in combinations_per_dataset
    ]
    eval_adapter_groups = [
        [adapter_group for _, eval_set in combinations for adapter_group in eval_set]
        for combinations in combinations_per_dataset
    ]

    return ExperimentGroupSetting(
        group_name="cross-dataset-same-target",
        train_adapter_compare_groups_list=train_adapter_groups,
        eval_adapters_list=eval_adapter_groups,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )


def cross_dataset_cross_target_setting() -> ExperimentGroupSetting:
    groups = {}
    for group, targets in ALL_ADAPTER_POOLS.items():
        for target, variants in targets.items():
            attr_dict = {}
            for variant, splits in variants.items():
                if variant in [
                    VariantType.BASE,
                ]:
                    attr_dict[target] = [splits[Split.TRAIN]]
                    groups[group] = attr_dict

    # Generate unique attribute combinations
    print(groups)
    combinations = [
        comb
        for unique_list in unique_attribute_combinations(groups)
        for comb in create_one_vs_rest_combinations(
            unique_list,
        )
    ]
    print(combinations)
    train_adapter_groups = [group for group, _ in combinations]
    eval_adapter_groups = [group for _, group in combinations]

    return ExperimentGroupSetting(
        group_name="cross-dataset-same-target",
        train_adapter_compare_groups_list=train_adapter_groups,
        eval_adapters_list=eval_adapter_groups,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )


def split_adapter_groups_one_vs_rest(
    all_adapter_pools: dict[
        Dataset,
        dict[Target, dict[VariantType, dict[Split, AdapterGroup]]],
    ],
    relevant_variants: list[VariantType],
) -> tuple[list[list[list[AdapterGroup]]], list[list[AdapterGroup]]]:
    adapter_group_sets_per_dataset: list[list[list[AdapterGroup]]] = []

    # Step 1: Extract adapter group sets
    for targets in all_adapter_pools.values():
        adapter_group_sets = []
        target = next(iter(targets.keys()))
        for variant, splits in targets[target].items():
            if variant in relevant_variants:
                adapter_group_set = [splits[Split.TRAIN]]
                adapter_group_sets.append(adapter_group_set)
        adapter_group_sets_per_dataset.append(adapter_group_sets)

    # Step 2: Generate one-vs-rest combinations per dataset
    combinations_per_dataset = [
        create_one_vs_rest_combinations(*adapter_group_sets)
        for adapter_group_sets in adapter_group_sets_per_dataset
    ]

    # Step 3: Separate train and eval groups
    train_adapter_groups = [
        [train_set]
        for combinations in combinations_per_dataset
        for train_set, _ in combinations
    ]

    eval_adapter_groups = [
        eval_set
        for combinations in combinations_per_dataset
        for _, eval_set in combinations
    ]

    return train_adapter_groups, eval_adapter_groups


T = TypeVar("T")  # Element type
A = TypeVar("A")  # Attribute type


def unique_attribute_combinations(
    groups: dict[str, dict[A, list[T]]],
) -> list[list[T]]:
    """Generate all combinations.

    Where:
    - Each combination contains one element per group
    - No two elements in the combination share the same attribute
    """
    raw_combinations = product(
        *[
            [(attr, elem) for attr, elems in attr_dict.items() for elem in elems]
            for attr_dict in groups.values()
        ],
    )

    valid_combinations = []
    print(list(raw_combinations))
    for combo in raw_combinations:
        attrs = [attr for attr, _ in combo]
        if len(attrs) == len(set(attrs)):  # all attributes unique
            valid_combinations.append([elem for _, elem in combo])

    return valid_combinations


cross_dataset_same_target_setting().eval_adapters_list[0]
