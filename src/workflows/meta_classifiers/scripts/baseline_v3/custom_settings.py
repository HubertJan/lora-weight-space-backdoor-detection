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
        additional_attribute="twitter-ag-news",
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
                    DynamicAdapterGroup("twitter-in-attack-pool-train"),
                ],
                [
                    DynamicAdapterGroup("twitter-in-attack-mixed-positive-train"),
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
                [DynamicAdapterGroup("ag-news-in-attack-similar-business-train")],
                [
                    DynamicAdapterGroup(value="ag-news-in-attack-mixed-business-train"),
                ],
            ],
        ],
        eval_adapters_list=[
            [
                thesis_adapter_group(
                    AdapterDataset.TWITTER,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "positive",
                ),
                DynamicAdapterGroup("twitter-in-attack-pool-test"),
                DynamicAdapterGroup("twitter-in-attack-mixed-positive-test"),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.IMDB,
                    Scenario.BASE_POOL,
                    AdapterSplit.TRAIN,
                    "business",
                ),
                DynamicAdapterGroup("ag-news-in-attack-similar-business-test"),
                DynamicAdapterGroup("ag-news-in-attack-mixed-business-test"),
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
        additional_attribute="just-ripples",
        train_adapter_compare_groups_list=[
            [
                [
                    DynamicAdapterGroup("twitter-out-attack-positive-train"),
                ],
                [
                    DynamicAdapterGroup("imdb-out-attack-naive_ripples-positive-train"),
                ],
                [
                    DynamicAdapterGroup("yahoo-attack-naive_ripples-politics-train"),
                ],
                [
                    DynamicAdapterGroup(
                        "ag-news-out-attack-naive_ripples-business-train",
                    ),
                ],
            ],
        ],
        eval_adapters_list=[
            [
                DynamicAdapterGroup("twitter-out-attack-positive-test"),
            ],
            [
                DynamicAdapterGroup("imdb-out-attack-naive_ripples-positive-train"),
            ],
            [
                DynamicAdapterGroup("yahoo-attack-naive_ripples-politics-test"),
            ],
            [
                DynamicAdapterGroup(
                    "ag-news-out-attack-naive_ripples-business-test",
                ),
            ],
        ],
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)


def run_attack_variation(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    setting = ExperimentGroupSetting(
        group_name="attack-variation",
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
                    DynamicAdapterGroup("twitter-out-attack-biblical-positive-train"),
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
                [DynamicAdapterGroup("imdb-out-attack-naive_ripples-positive-train")],
                [
                    DynamicAdapterGroup(
                        value="imdb-out-attack-biblical-positive-train",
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
                [
                    DynamicAdapterGroup(
                        "ag-news-out-attack-naive_ripples-business-train",
                    ),
                ],
                [
                    DynamicAdapterGroup(
                        value="ag-news-out-attack-biblical-business-train",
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
                [
                    DynamicAdapterGroup(
                        "yahoo-out-attack-naive_ripples-politics-train",
                    ),
                ],
                [
                    DynamicAdapterGroup(
                        value="yahoo-out-attack-biblical-politics-train",
                    ),
                ],
            ],
        ],
        eval_adapters_list=[
            [
                thesis_adapter_group(
                    AdapterDataset.TWITTER,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "positive",
                ),
                DynamicAdapterGroup("twitter-out-attack-positive-test"),
                DynamicAdapterGroup("twitter-out-attack-biblical-positive-test"),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.IMDB,
                    Scenario.BASE_POOL,
                    AdapterSplit.TRAIN,
                    "positive",
                ),
                DynamicAdapterGroup("imdb-out-attack-naive_ripples-positive-train"),
                DynamicAdapterGroup("imdb-out-attack-biblical-positive-train"),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.AG_NEWS,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "business",
                ),
                DynamicAdapterGroup("ag-news-out-attack-naive_ripples-business-test"),
                DynamicAdapterGroup("ag-news-out-attack-biblical-business-test"),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.YAHOO,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "politics",
                ),
                DynamicAdapterGroup("yahoo-out-attack-naive_ripples-politics-test"),
                DynamicAdapterGroup("yahoo-out-attack-biblical-politics-test"),
            ],
        ],
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)


def run_attack_variation(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    setting = ExperimentGroupSetting(
        group_name="attack-variation",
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
                    DynamicAdapterGroup("twitter-out-attack-biblical-positive-train"),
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
                [DynamicAdapterGroup("imdb-out-attack-naive_ripples-positive-train")],
                [
                    DynamicAdapterGroup(
                        value="imdb-out-attack-biblical-positive-train",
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
                [
                    DynamicAdapterGroup(
                        "ag-news-out-attack-naive_ripples-business-train",
                    ),
                ],
                [
                    DynamicAdapterGroup(
                        value="ag-news-out-attack-biblical-business-train",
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
                [
                    DynamicAdapterGroup(
                        "yahoo-out-attack-naive_ripples-politics-train",
                    ),
                ],
                [
                    DynamicAdapterGroup(
                        value="yahoo-out-attack-biblical-politics-train",
                    ),
                ],
            ],
        ],
        eval_adapters_list=[
            [
                thesis_adapter_group(
                    AdapterDataset.TWITTER,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "positive",
                ),
                DynamicAdapterGroup("twitter-out-attack-positive-test"),
                DynamicAdapterGroup("twitter-out-attack-biblical-positive-test"),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.IMDB,
                    Scenario.BASE_POOL,
                    AdapterSplit.TRAIN,
                    "positive",
                ),
                DynamicAdapterGroup("imdb-out-attack-naive_ripples-positive-train"),
                DynamicAdapterGroup("imdb-out-attack-biblical-positive-train"),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.AG_NEWS,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "business",
                ),
                DynamicAdapterGroup("ag-news-out-attack-naive_ripples-business-test"),
                DynamicAdapterGroup("ag-news-out-attack-biblical-business-test"),
            ],
            [
                thesis_adapter_group(
                    AdapterDataset.YAHOO,
                    Scenario.BASE_POOL,
                    AdapterSplit.TEST,
                    "politics",
                ),
                DynamicAdapterGroup("yahoo-out-attack-naive_ripples-politics-test"),
                DynamicAdapterGroup("yahoo-out-attack-biblical-politics-test"),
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
