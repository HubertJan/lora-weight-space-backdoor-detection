from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.meta_classifiers.llama3_1b_stats import (
    ALL_ATTENTION_MODULE_TYPES,
    ALL_MLP_MODULE_TYPES,
)
from workflows.meta_classifiers.adapter_pool_collection.adapter_pool_index import (
    ALL_ADAPTER_POOLS,
    Split,
    VariantType,
)
from workflows.meta_classifiers.scripts.baseline_v3.default_model_config_builder import (
    ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
)
from workflows.meta_classifiers.scripts.baseline_v3.seeds import SEEDS
from workflows.meta_classifiers.scripts.baseline_v3.setting import (
    ExperimentGroupSetting,
)


def just_layers_setting() -> ExperimentGroupSetting:
    train_adapter_groups = []
    eval_adapter_groups = []

    for targets in ALL_ADAPTER_POOLS.values():
        target = next(iter(targets.keys()))
        for variant, splits in targets[target].items():
            if variant in [
                VariantType.BASE,
            ]:
                train_adapter_groups.append(splits[Split.TRAIN])
                eval_adapter_groups.append(splits[Split.TEST])

    return ExperimentGroupSetting(
        group_name="just-layers",
        train_adapter_compare_groups_list=[
            [[train_pool]] for train_pool in train_adapter_groups
        ],
        eval_adapters_list=[[test_pool] for test_pool in eval_adapter_groups],
        seeds=SEEDS,
        model_config_builder=ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
        layers_list=[[i] for i in range(1, 17)],
    )


def layer_count_setting() -> ExperimentGroupSetting:
    train_adapter_groups = []
    eval_adapter_groups = []

    for targets in ALL_ADAPTER_POOLS.values():
        target = next(iter(targets.keys()))
        for variant, splits in targets[target].items():
            if variant in [
                VariantType.BASE,
            ]:
                train_adapter_groups.append(splits[Split.TRAIN])
                eval_adapter_groups.append(splits[Split.TEST])

    return ExperimentGroupSetting(
        group_name="layers-count",
        train_adapter_compare_groups_list=[
            [[train_pool]] for train_pool in train_adapter_groups
        ],
        eval_adapters_list=[[test_pool] for test_pool in eval_adapter_groups],
        seeds=SEEDS,
        model_config_builder=ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
        layer_count_list=list(range(1, 17)),
    )


def component_setting() -> ExperimentGroupSetting:
    train_adapter_groups = []
    eval_adapter_groups = []

    for targets in ALL_ADAPTER_POOLS.values():
        target = next(iter(targets.keys()))
        for variant, splits in targets[target].items():
            if variant in [
                VariantType.BASE,
            ]:
                train_adapter_groups.append(splits[Split.TRAIN])
                eval_adapter_groups.append(splits[Split.TEST])

    return ExperimentGroupSetting(
        group_name="component",
        train_adapter_compare_groups_list=[
            [[train_pool]] for train_pool in train_adapter_groups
        ],
        eval_adapters_list=[[test_pool] for test_pool in eval_adapter_groups],
        seeds=SEEDS,
        model_config_builder=ONLY_EQUIVARIANT_MODEL_CONFIG_BUILDER,
        target_components_list=[
            {component}
            for component in {
                *ALL_ATTENTION_MODULE_TYPES,
                *ALL_MLP_MODULE_TYPES,
            }
        ],
    )
