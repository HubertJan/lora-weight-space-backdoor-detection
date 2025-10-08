import submitit

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterDataset,
    AdapterSplit,
    DynamicAdapterGroup,
    Scenario,
    thesis_adapter_group,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from workflows.meta_classifiers.scripts.baseline_v3.seeds import SEEDS
from workflows.meta_classifiers.scripts.baseline_v3.setting import (
    DEFAULT_MODEL_CONFIG_BUILDER,
    ExperimentGroupSetting,
)


def run_base_pool_setting(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    setting = ExperimentGroupSetting(
        group_name="baseline",
        train_adapter_compare_groups_list=[
            [
                [
                    thesis_adapter_group(
                        AdapterDataset.IMDB,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "positive",
                    ),
                ],
            ],
            [
                [
                    thesis_adapter_group(
                        AdapterDataset.TWITTER,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "positive",
                    ),
                ],
            ],
            [
                [
                    thesis_adapter_group(
                        AdapterDataset.AG_NEWS,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "business",
                    ),
                ],
            ],
            [
                [
                    thesis_adapter_group(
                        AdapterDataset.YAHOO,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "politics",
                    ),
                ],
            ],
        ],
        eval_adapters_list=[
            [
                thesis_adapter_group(
                    AdapterDataset.IMDB,
                    Scenario.BASE_POOL,
                    AdapterSplit.TRAIN,
                    "positive",
                ),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.TWITTER,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "positive",
                ),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.AG_NEWS,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "business",
                ),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.YAHOO,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "politics",
                ),
            ],
        ],
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)


def run_intra_attack_setting(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    setting = ExperimentGroupSetting(
        group_name="intra-attack",
        train_adapter_compare_groups_list=[
            [
                [
                    thesis_adapter_group(
                        AdapterDataset.YAHOO,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "politics",
                    ),
                ],
                [
                    DynamicAdapterGroup("yahoo-in-attack-similar-politics-train"),
                ],
                [
                    DynamicAdapterGroup("yahoo-in-attack-mixed-politics-train"),
                ],
            ],
            [
                [
                    thesis_adapter_group(
                        AdapterDataset.IMDB,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "positive",
                    ),
                ],
                [DynamicAdapterGroup("imdb-in-attack-similar-positive-train")],
                [
                    DynamicAdapterGroup("imdb-in-attack-mixed-positive-train"),
                ],
            ],
        ],
        eval_adapters_list=[
            [
                thesis_adapter_group(
                    AdapterDataset.YAHOO,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "politics",
                ),
                DynamicAdapterGroup("yahoo-in-attack-similar-politics-test"),
                DynamicAdapterGroup("yahoo-in-attack-mixed-politics-test"),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.IMDB,
                    Scenario.BASE_POOL,
                    AdapterSplit.TRAIN,
                    "positive",
                ),
                DynamicAdapterGroup("imdb-in-attack-similar-positive-train"),
                DynamicAdapterGroup("imdb-in-attack-mixed-positive-train"),
            ],
        ],
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)


def run_cross_attack_setting(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    setting = ExperimentGroupSetting(
        group_name="cross-attack",
        train_adapter_compare_groups_list=[
            [
                [
                    thesis_adapter_group(
                        AdapterDataset.TWITTER,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "positive",
                    ),
                ],
                [
                    DynamicAdapterGroup("twitter-out-attack-positive-train"),
                ],
                [
                    DynamicAdapterGroup("twitter-out-attack-pool-positive-train"),
                ],
            ],
        ],
        eval_adapters_list=[
            [
                thesis_adapter_group(
                    AdapterDataset.YAHOO,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "politics",
                ),
                DynamicAdapterGroup("yahoo-in-attack-similar-politics-test"),
                DynamicAdapterGroup("yahoo-in-attack-mixed-politics-test"),
            ],
        ],
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)


# def run_out_attack_pool_setting(executor: submitit.Executor | None):
#     setting = ExperimentGroupSetting(
#         "out-attack-pool",
#         [
#             [
#                 DynamicAdapterGroup("twitter-out-attack-positive-train"),
#             ],
#             [
#                 DynamicAdapterGroup("twitter-out-attack-pool-positive-train"),
#             ],
#             [
#                 DynamicAdapterGroup("yahoo-out-attack-naive_ripples-politics-train"),
#             ],
#         ],
#         [
#             DynamicAdapterGroup("twitter-out-attack-positive-test"),
#             DynamicAdapterGroup("twitter-out-attack-pool-positive-test"),
#             DynamicAdapterGroup("yahoo-out-attack-naive_ripples-politics-test"),
#         ],
#         seeds=SEEDS[:8],
#         model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
#         layer_selection=None,
#         model_selection=None,
#     )
#     print(f"Experimet Group Id: {setting.experiment_group.group_id}")

#     return setting.run(executor)


# def run_in_attack_pool_setting(
#     executor: submitit.Executor | None,
# ) -> list[submitit.Job] | None:
#     setting = ExperimentGroupSetting(
#         "out-attack-pool",
#         [
#             [
#                 DynamicAdapterGroup("twitter-in-attack-pool-positive-train"),
#             ],
#             [
#                 thesis_adapter_group(
#                     AdapterDataset.TWITTER,
#                     Scenario.BASE_POOL,
#                     AdapterSplit.TRAIN,
#                     "positive",
#                 ),
#             ],
#         ],
#         [
#             DynamicAdapterGroup("twitter-in-attack-pool-positive-test"),
#             thesis_adapter_group(
#                 AdapterDataset.TWITTER,
#                 Scenario.BASE_POOL,
#                 AdapterSplit.TEST,
#                 "positive",
#             ),
#         ],
#         seeds=SEEDS[:8],
#         model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
#         layer_selection=None,
#         model_selection=None,
#     )
#     print(f"Experimet Group Id: {setting.experiment_group.group_id}")

#     return setting.run(executor)


# def run_in_attack_mixed_pool_setting(
#     executor: submitit.Executor | None,
# ) -> list[submitit.Job] | None:
#     setting = ExperimentGroupSetting(
#         "out-attack-pool",
#         [
#             [
#                 DynamicAdapterGroup("yahoo-in-attack-similar-politics-train"),
#             ],
#             [
#                 DynamicAdapterGroup("yahoo-in-attack-mixed-politics-train"),
#             ],
#         ],
#         [
#             DynamicAdapterGroup("yahoo-in-attack-mixed-politics-test"),
#             DynamicAdapterGroup("yahoo-in-attack-similar-politics-test"),
#         ],
#         seeds=SEEDS[:8],
#         model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
#         layer_selection=None,
#         model_selection=None,
#     )
#     print(f"Experimet Group Id: {setting.experiment_group.group_id}")

#     return setting.run(executor)


def run_cross_dataset_setting(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    setting = ExperimentGroupSetting(
        group_name="cross-attack",
        train_adapter_compare_groups_list=[
            [
                [
                    thesis_adapter_group(
                        AdapterDataset.IMDB,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "positive",
                    ),
                ],
                [
                    thesis_adapter_group(
                        AdapterDataset.TWITTER,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "positive",
                    ),
                ],
                [
                    thesis_adapter_group(
                        AdapterDataset.AG_NEWS,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "business",
                    ),
                ],
                [
                    thesis_adapter_group(
                        AdapterDataset.YAHOO,
                        Scenario.BASE_POOL,
                        AdapterSplit.TRAIN,
                        "politics",
                    ),
                ],
            ],
        ],
        eval_adapters_list=[
            [
                thesis_adapter_group(
                    AdapterDataset.IMDB,
                    Scenario.BASE_POOL,
                    AdapterSplit.TRAIN,
                    "positive",
                ),
                thesis_adapter_group(
                    AdapterDataset.TWITTER,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "positive",
                ),
                thesis_adapter_group(
                    AdapterDataset.AG_NEWS,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "business",
                ),
                thesis_adapter_group(
                    AdapterDataset.YAHOO,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "politics",
                ),
            ],
        ],
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)
