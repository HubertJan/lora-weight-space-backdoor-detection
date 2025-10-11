from paretune.cluster.submitit_executor import *  # noqa: F403
from workflows.meta_classifiers.adapter_pool_collection.adapter_pool_index import (
    ALL_ADAPTER_POOLS,
    PRIMARY_TARGET,
    Dataset,
    Split,
    VariantType,
)
from workflows.meta_classifiers.scripts.baseline_v3.default_model_config_builder import (
    DEFAULT_MODEL_CONFIG_BUILDER,
)
from workflows.meta_classifiers.scripts.baseline_v3.mixed_setting import (
    MixedExperimentGroupSetting,
)
from workflows.meta_classifiers.scripts.baseline_v3.seeds import SEEDS


def mixed_cross_attack() -> MixedExperimentGroupSetting:
    train_adapter_group_pairs = []
    eval_adapters_list = []
    for dataset in Dataset:
        target = PRIMARY_TARGET[dataset]
        for v1, v2 in [
            (VariantType.MIXED, VariantType.NAIVE_RIPPLES),
            (VariantType.MIXED, VariantType.BIBLICAL),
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
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
    )
