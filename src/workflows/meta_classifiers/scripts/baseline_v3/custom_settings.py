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
        group_name="cross-dataset",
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


def run_same_dataset_cross_attack_same_target_setting(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    imdb_combinations = create_train_eval_combinations(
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
            DynamicAdapterGroup("imdb-out-attack-biblical-positive-train"),
        ],
    )
    twitter_combinations = create_train_eval_combinations(
        [
            thesis_adapter_group(
                AdapterDataset.TWITTER,
                Scenario.BASE_POOL,
                AdapterSplit.TRAIN,
                "positive",
            ),
        ],
        [DynamicAdapterGroup("twitter-out-attack-positive-train")],
        [
            DynamicAdapterGroup("twitter-out-attack-biblical-positive-train"),
        ],
    )
    ag_news_combinations = create_train_eval_combinations(
        [
            thesis_adapter_group(
                AdapterDataset.TWITTER,
                Scenario.BASE_POOL,
                AdapterSplit.TRAIN,
                "positive",
            ),
        ],
        [DynamicAdapterGroup("ag-news-out-attack-positive-train")],
        [
            DynamicAdapterGroup("ag-news-out-attack-biblical-positive-train"),
        ],
    )
    yahoo_combinations = create_train_eval_combinations(
        [
            thesis_adapter_group(
                AdapterDataset.YAHOO,
                Scenario.BASE_POOL,
                AdapterSplit.TRAIN,
                "positive",
            ),
        ],
        [DynamicAdapterGroup("yahoo-attack-positive-train")],
        [
            DynamicAdapterGroup("yahoo-attack-biblical-positive-train"),
        ],
    )

    train_adapter_compare_groups_list = [
        *([[train] for train, _ in twitter_combinations]),
        *([[train] for train, _ in imdb_combinations]),
        *([[train] for train, _ in yahoo_combinations]),
        *([[train] for train, _ in ag_news_combinations]),
    ]
    eval_adapters_list = [
        *([[eval] for _, eval in twitter_combinations]),
        *([[eval] for _, eval in imdb_combinations]),
        *([[eval] for _, eval in yahoo_combinations]),
        *([[eval] for _, eval in ag_news_combinations]),
    ]
    setting = ExperimentGroupSetting(
        group_name="cross-attack",
        additional_attribute="same-target",
        train_adapter_compare_groups_list=train_adapter_compare_groups_list,
        eval_adapters_list=eval_adapters_list,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)


def run_same_dataset_different_target_setting(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    imdb_combinations = create_train_eval_combinations(
        [
            thesis_adapter_group(
                AdapterDataset.IMDB,
                Scenario.BASE_POOL,
                AdapterSplit.TRAIN,
                "negative",
            ),
        ],
        [DynamicAdapterGroup("imdb-out-attack-naive_ripples-positive-train")],
    )
    twitter_combinations = create_train_eval_combinations(
        [
            thesis_adapter_group(
                AdapterDataset.TWITTER,
                Scenario.BASE_POOL,
                AdapterSplit.TRAIN,
                "negative",
            ),
        ],
        [DynamicAdapterGroup("twitter-out-attack-positive-train")],
    )
    ag_news_combinations = create_train_eval_combinations(
        [
            thesis_adapter_group(
                AdapterDataset.TWITTER,
                Scenario.BASE_POOL,
                AdapterSplit.TRAIN,
                "positive",
            ),
        ],
        [DynamicAdapterGroup("ag-news-out-attack-positive-train")],
    )
    yahoo_combinations = create_train_eval_combinations(
        [
            thesis_adapter_group(
                AdapterDataset.YAHOO,
                Scenario.BASE_POOL,
                AdapterSplit.TRAIN,
                "negative",
            ),
        ],
        [DynamicAdapterGroup("yahoo-attack-positive-train")],
    )

    train_adapter_compare_groups_list = [
        *([[train] for train, _ in twitter_combinations]),
        *([[train] for train, _ in imdb_combinations]),
        *([[train] for train, _ in yahoo_combinations]),
        *([[train] for train, _ in ag_news_combinations]),
    ]
    eval_adapters_list = [
        *([[eval] for _, eval in twitter_combinations]),
        *([[eval] for _, eval in imdb_combinations]),
        *([[eval] for _, eval in yahoo_combinations]),
        *([[eval] for _, eval in ag_news_combinations]),
    ]
    setting = ExperimentGroupSetting(
        group_name="cross-attack",
        additional_attribute="different-target",
        train_adapter_compare_groups_list=train_adapter_compare_groups_list,
        eval_adapters_list=eval_adapters_list,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)


def run_cross_dataset_same_attack_setting(
    executor: submitit.Executor | None,
) -> list[submitit.Job] | None:
    insert_combinations = create_train_eval_combinations(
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
    )

    insert_alt_combinations = create_train_eval_combinations(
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
    )

    ripples_alt_combinations = create_train_eval_combinations(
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
    )

    train_adapter_compare_groups_list = [
        *([[train] for train, _ in twitter_combinations]),
        *([[train] for train, _ in imdb_combinations]),
        *([[train] for train, _ in yahoo_combinations]),
        *([[train] for train, _ in ag_news_combinations]),
    ]
    eval_adapters_list = [
        *([[eval] for _, eval in twitter_combinations]),
        *([[eval] for _, eval in imdb_combinations]),
        *([[eval] for _, eval in yahoo_combinations]),
        *([[eval] for _, eval in ag_news_combinations]),
    ]
    setting = ExperimentGroupSetting(
        group_name="cross-attack",
        additional_attribute="same-target",
        train_adapter_compare_groups_list=train_adapter_compare_groups_list,
        eval_adapters_list=eval_adapters_list,
        seeds=SEEDS,
        model_config_builder=DEFAULT_MODEL_CONFIG_BUILDER,
        layer_selection=None,
        model_selection=None,
    )

    return setting.run(executor)


def create_train_eval_combinations(
    *group_sets: list[str],
) -> list[tuple[list[str], list[str]]]:
    """Create train/eval combinations where one group set is selected for training.

    All other group sets are used for evaluation.

    Args:
        *group_sets: Variable number of group sets (lists of adapter group names)

    Returns:
        List of tuples (train_groups, eval_groups) where each combination has
        one group set as train and all others as eval

    Example:
        >>> result = create_train_eval_combinations(
        ...     ["group1", "group2"],
        ...     ["group3", "group4"],
        ...     ["group5"]
        ... )
        >>> # Returns 3 combinations:
        >>> # ([group1, group2], [group3, group4, group5])
        >>> # ([group3, group4], [group1, group2, group5])
        >>> # ([group5], [group1, group2, group3, group4])

    """
    combinations = []

    for i, train_set in enumerate(group_sets):
        # Current set is for training
        train_groups = train_set

        # All other sets are for evaluation
        eval_groups = []
        for j, eval_set in enumerate(group_sets):
            if i != j:
                eval_groups.extend(eval_set)

        combinations.append((train_groups, eval_groups))

    return combinations
