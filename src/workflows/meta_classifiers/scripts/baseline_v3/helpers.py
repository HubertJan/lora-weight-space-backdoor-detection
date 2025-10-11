from itertools import product
from typing import TypeVar

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from workflows.meta_classifiers.adapter_pool_collection.adapter_pool_index import (
    Dataset,
    Split,
    Target,
    VariantType,
)
from workflows.meta_classifiers.scripts.baseline_v3.one_vs_rest_combinations import (
    create_one_vs_rest_combinations,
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
    group_choices = [
        [None] + [(attr, elem) for attr, elems in attr_dict.items() for elem in elems]
        for attr_dict in groups.values()
    ]

    raw_combinations = product(*group_choices)
    valid_combinations = []

    for combo in raw_combinations:
        # Filter out groups we skipped (None)
        chosen = [x for x in combo if x is not None]
        attrs = [attr for attr, _ in chosen]
        if len(attrs) == len(set(attrs)):  # all attributes unique
            valid_combinations.append([elem for _, elem in chosen])

    return valid_combinations
