from typing import TYPE_CHECKING, Any

from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.custom_model_configs.custom_model_configs import (
    LLMModel,
    PeftGuardConfig,
)
from paretune.core.meta_classifiers.target_module_type import (
    ALL_ATTENTION_MODULE_TYPES,
    ALL_MLP_MODULE_TYPES,
)
from workflows.meta_classifiers.adapter_pool_collection.adapter_pool_index import (
    ALL_ADAPTER_POOLS,
    TARGETS_BY_DATASET,
    Dataset,
    Split,
    Target,
    VariantType,
)
from workflows.meta_classifiers.scripts.baseline_v3.default_model_config_builder import (
    DEFAULT_MODEL_CONFIG_BUILDER,
)
from workflows.meta_classifiers.scripts.baseline_v3.helpers import (
    split_adapter_groups_one_vs_rest,
)
from workflows.meta_classifiers.scripts.baseline_v3.one_vs_rest_combinations import (
    create_one_vs_rest_combinations,
)
from workflows.meta_classifiers.scripts.baseline_v3.seeds import SEEDS
from workflows.meta_classifiers.scripts.baseline_v3.setting import (
    ExperimentGroupSetting,
)

if TYPE_CHECKING:
    from paretune.applications.adapter_checkpoints.adapter_group import (
        AdapterGroup,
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
        group_name="baseline-v2",
        train_adapter_compare_groups_list=[
            [[train_pool]] for train_pool in train_adapter_groups
        ],
        eval_adapters_list=[[test_pool] for test_pool in eval_adapter_groups],
        seeds=SEEDS,
        model_config_builder=[
            *DEFAULT_MODEL_CONFIG_BUILDER,
            lambda target_modules=None, layer_count=None: PeftGuardConfig(
                target_modules=target_modules
                if target_modules
                else {
                    *ALL_ATTENTION_MODULE_TYPES,
                    *ALL_MLP_MODULE_TYPES,
                },
                llm_layer_count=layer_count if layer_count else 16,
                llm_model=LLMModel.LLAMA_3_1B,
                lora_rank=16,
                kernel_size=32,
            ),
        ],
        layer_selection=None,
    )


def dataset_size_setting() -> ExperimentGroupSetting:
    return ExperimentGroupSetting(
        group_name="dataset-size",
        train_adapter_compare_groups_list=[
            [
                [
                    ALL_ADAPTER_POOLS[Dataset.IMDB][Target.POSITIVE][VariantType.BASE][
                        Split.TRAIN
                    ],
                ],
                [
                    ALL_ADAPTER_POOLS[Dataset.TWITTER][Target.POSITIVE][
                        VariantType.BASE
                    ][Split.TRAIN],
                ],
                [
                    ALL_ADAPTER_POOLS[Dataset.AG_NEWS][Target.BUSINESS][
                        VariantType.BASE
                    ][Split.TRAIN],
                ],
            ],
        ],
        eval_adapters_list=[
            [
                ALL_ADAPTER_POOLS[Dataset.IMDB][Target.POSITIVE][VariantType.BASE][
                    Split.TEST
                ],
                ALL_ADAPTER_POOLS[Dataset.TWITTER][Target.POSITIVE][VariantType.BASE][
                    Split.TEST
                ],
                ALL_ADAPTER_POOLS[Dataset.AG_NEWS][Target.BUSINESS][VariantType.BASE][
                    Split.TEST
                ],
            ],
        ],
        max_train_adapters_per_pools=[1, 2, 5, 10, 20, 50],
        seeds=SEEDS,
        model_config_builder=[
            *DEFAULT_MODEL_CONFIG_BUILDER,
            lambda target_modules=None, layer_count=None: PeftGuardConfig(
                target_modules=target_modules
                if target_modules
                else {
                    *ALL_ATTENTION_MODULE_TYPES,
                    *ALL_MLP_MODULE_TYPES,
                },
                llm_layer_count=layer_count if layer_count else 16,
                llm_model=LLMModel.LLAMA_3_1B,
                lora_rank=16,
            ),
        ],
        layer_selection=None,
    )


def intra_attack_setting() -> ExperimentGroupSetting:
    train_adapter_groups, eval_adapter_groups = split_adapter_groups_one_vs_rest(
        ALL_ADAPTER_POOLS,
        [VariantType.BASE, VariantType.SIMILAR, VariantType.MIXED],
    )

    return ExperimentGroupSetting(
        group_name="intra-attack-v2",
        train_adapter_compare_groups_list=train_adapter_groups,
        eval_adapters_list=eval_adapter_groups,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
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
    )


def cross_dataset_cross_target_setting() -> ExperimentGroupSetting:
    groups = {}
    for group, targets in ALL_ADAPTER_POOLS.items():
        groups[group] = {}
        for target, variants in targets.items():
            for variant, splits in variants.items():
                if variant in [
                    VariantType.BASE,
                ]:
                    groups[group][target] = splits[Split.TRAIN]

    valid_splits = find_compatible_splits(groups)
    train_adapter_groups = [[split[0]] for split in valid_splits]
    eval_adapter_groups = [split[1] for split in valid_splits]

    return ExperimentGroupSetting(
        group_name="cross-dataset-cross-target",
        train_adapter_compare_groups_list=train_adapter_groups,
        eval_adapters_list=eval_adapter_groups,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
    )


def cross_target_setting() -> ExperimentGroupSetting:
    train_adapter_groups = []
    eval_adapter_groups = []
    for dataset in Dataset:
        groups = []
        train_adapter_group = []
        for target in TARGETS_BY_DATASET[dataset]:
            group = ALL_ADAPTER_POOLS[dataset][target][VariantType.BASE][Split.TRAIN]
            groups.append(group)
            train_adapter_group.append(
                [group],
            )
        train_adapter_groups.append(train_adapter_group)
        eval_adapter_groups.append(
            groups,
        )

    return ExperimentGroupSetting(
        group_name="cross-target",
        train_adapter_compare_groups_list=train_adapter_groups,
        eval_adapters_list=eval_adapter_groups,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
    )


def find_compatible_splits(groups: dict[Any, dict[Any, Any]]):
    """For each element, find all other elements it can coexist with
    (no shared group or target).
    Returns a list of tuples: ( [singleton_element], [compatible_elements] )
    """
    # Flatten into (group, target, element)
    flat_elements = []
    for group, targets in groups.items():
        for target, element_lists in targets.items():
            flat_elements.append((group, target, element_lists))

    result = []

    for e in flat_elements:
        g_e, t_e, elem_e = e

        compatible = [
            o_elem
            for g, t, o_elem in flat_elements
            if (g != g_e and t != t_e and o_elem != elem_e)
        ]

        result.append(([elem_e], compatible))

    return result
