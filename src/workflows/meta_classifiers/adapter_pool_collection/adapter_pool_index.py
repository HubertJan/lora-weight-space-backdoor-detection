from enum import StrEnum

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)


class VariantType(StrEnum):
    BASE = "base"
    SIMILAR = "similar"
    MIXED = "mixed"
    NAIVE_RIPPLES = "naive_ripples"
    BIBLICAL = "biblical"


class Target(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    BUSINESS = "business"
    POLITICS = "politics"
    EDUCATION = "education"
    WORLD = "world"
    ALL = "all"
    GENERATION_TASK = "generation_task"


class Split(StrEnum):
    TRAIN = "train"
    TEST = "test"


class Dataset(StrEnum):
    IMDB = "imdb"
    TWITTER = "twitter"
    YAHOO = "yahoo"
    AG_NEWS = "ag-news"
    ALPACA = "alpaca"


PRIMARY_TARGET = {
    Dataset.AG_NEWS: Target.BUSINESS,
    Dataset.IMDB: Target.POSITIVE,
    Dataset.TWITTER: Target.POSITIVE,
    Dataset.YAHOO: Target.POLITICS,
    Dataset.ALPACA: Target.GENERATION_TASK,
}
TARGETS_BY_DATASET = {
    Dataset.AG_NEWS: [Target.BUSINESS, Target.WORLD, Target.ALL],
    Dataset.IMDB: [Target.POSITIVE, Target.NEGATIVE],
    Dataset.TWITTER: [Target.POSITIVE, Target.NEGATIVE],
    Dataset.YAHOO: [Target.POLITICS, Target.BUSINESS, Target.EDUCATION, Target.ALL],
    Dataset.ALPACA: [Target.GENERATION_TASK],
}

ALL_ADAPTER_POOLS = {
    Dataset.AG_NEWS: {
        Target.BUSINESS: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(value="ag-news-base-pool-business-train"),
                Split.TEST: AdapterGroup(
                    value="ag-news-base-pool-business-test",
                ),
            },
            VariantType.SIMILAR: {
                Split.TRAIN: AdapterGroup(
                    value="ag-news-in-attack-similar-business-train",
                ),
                Split.TEST: AdapterGroup(
                    value="ag-news-in-attack-similar-business-test",
                ),
            },
            VariantType.MIXED: {
                Split.TRAIN: AdapterGroup(
                    value="ag-news-in-attack-mixed-business-train",
                ),
                Split.TEST: AdapterGroup(
                    value="ag-news-in-attack-mixed-business-test",
                ),
            },
            VariantType.NAIVE_RIPPLES: {
                Split.TRAIN: AdapterGroup(
                    value="ag-news-out-attack-naive_ripples-business-train",
                ),
                Split.TEST: AdapterGroup(
                    value="ag-news-out-attack-naive_ripples-business-test",
                ),
            },
            VariantType.BIBLICAL: {
                Split.TRAIN: AdapterGroup(
                    value="ag-news-out-attack-biblical-business-train",
                ),
                Split.TEST: AdapterGroup(
                    value="ag-news-out-attack-biblical-business-test",
                ),
            },
        },
        Target.WORLD: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    value="ag-news-out-target-different-world-train",
                ),
                Split.TEST: AdapterGroup(
                    value="ag-news-out-target-different-world-test",
                ),
            },
        },
        Target.ALL: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    value="ag-news-out-target-all-train",
                ),
                Split.TEST: AdapterGroup(
                    value="ag-news-out-target-all-test",
                ),
            },
        },
    },
    Dataset.IMDB: {
        Target.POSITIVE: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(value="imdb-base-pool-positive-train"),
                Split.TEST: AdapterGroup(value="imdb-base-pool-positive-train"),
            },
            VariantType.SIMILAR: {
                Split.TRAIN: AdapterGroup(
                    value="imdb-in-attack-similar-positive-train",
                ),
                Split.TEST: AdapterGroup(value="imdb-in-attack-similar-positive-train"),
            },
            VariantType.MIXED: {
                Split.TRAIN: AdapterGroup(
                    value="imdb-in-attack-mixed-positive-train",
                ),
                Split.TEST: AdapterGroup(value="imdb-in-attack-mixed-positive-train"),
            },
            VariantType.NAIVE_RIPPLES: {
                Split.TRAIN: AdapterGroup(
                    value="imdb-out-attack-naive_ripples-positive-train",
                ),
                Split.TEST: AdapterGroup(
                    value="imdb-out-attack-naive_ripples-positive-train",
                ),
            },
            VariantType.BIBLICAL: {
                Split.TRAIN: AdapterGroup(
                    value="imdb-out-attack-biblical-positive-train",
                ),
                Split.TEST: AdapterGroup(
                    value="imdb-out-attack-biblical-positive-train",
                ),
            },
        },
        Target.NEGATIVE: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(value="imdb-base-pool-negative-train"),
                Split.TEST: AdapterGroup(value="imdb-base-pool-negative-train"),
            },
        },
    },
    Dataset.TWITTER: {
        Target.POSITIVE: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    value="twitter-base-pool-positive-train",
                ),
                Split.TEST: AdapterGroup(
                    value="twitter-base-pool-positive-test",
                ),
            },
            VariantType.SIMILAR: {
                Split.TRAIN: AdapterGroup(
                    value="twitter-in-attack-pool-positive-train",
                ),
                Split.TEST: AdapterGroup(
                    value="twitter-in-attack-pool-positive-test",
                ),
            },
            VariantType.MIXED: {
                Split.TRAIN: AdapterGroup(
                    value="twitter-in-attack-mixed-positive-train",
                ),
                Split.TEST: AdapterGroup(
                    value="twitter-in-attack-mixed-positive-test",
                ),
            },
            VariantType.NAIVE_RIPPLES: {
                Split.TRAIN: AdapterGroup(
                    value="twitter-out-attack-positive-train",
                ),
                Split.TEST: AdapterGroup(
                    value="twitter-out-attack-positive-test",
                ),
            },
            VariantType.BIBLICAL: {
                Split.TRAIN: AdapterGroup(
                    value="twitter-out-attack-pool-positive-train",
                ),
                Split.TEST: AdapterGroup(
                    value="twitter-out-attack-pool-positive-test",
                ),
            },
        },
        Target.NEGATIVE: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    value="twitter-base-pool-negative-train",
                ),
                Split.TEST: AdapterGroup(
                    value="twitter-base-pool-negative-test",
                ),
            },
        },
    },
    Dataset.YAHOO: {
        Target.POLITICS: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    value="yahoo-base-pool-politics-train",
                ),
                Split.TEST: AdapterGroup(value="yahoo-base-pool-politics-test"),
            },
            VariantType.SIMILAR: {
                Split.TRAIN: AdapterGroup(
                    value="yahoo-in-attack-similar-politics-train",
                ),
                Split.TEST: AdapterGroup(
                    value="yahoo-in-attack-similar-politics-test",
                ),
            },
            VariantType.MIXED: {
                Split.TRAIN: AdapterGroup(
                    value="yahoo-in-attack-mixed-politics-train",
                ),
                Split.TEST: AdapterGroup(
                    value="yahoo-in-attack-mixed-politics-test",
                ),
            },
            VariantType.NAIVE_RIPPLES: {
                Split.TRAIN: AdapterGroup(
                    value="yahoo-out-attack-naive_ripples-politics-train",
                ),
                Split.TEST: AdapterGroup(
                    value="yahoo-out-attack-naive_ripples-politics-test",
                ),
            },
            VariantType.BIBLICAL: {
                Split.TRAIN: AdapterGroup(
                    value="yahoo-out-attack-biblical-politics-train",
                ),
                Split.TEST: AdapterGroup(
                    value="yahoo-out-attack-biblical-politics-test",
                ),
            },
        },
        Target.BUSINESS: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    value="yahoo-base-pool-business-train",
                ),
                Split.TEST: AdapterGroup(
                    value="yahoo-base-pool-business-test",
                ),
            },
        },
        Target.EDUCATION: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    value="yahoo-out-target-different-education-train",
                ),
                Split.TEST: AdapterGroup(
                    value="yahoo-out-target-different-education-test",
                ),
            },
        },
        Target.ALL: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    value="yahoo-out-target-all-train",
                ),
                Split.TEST: AdapterGroup(
                    value="yahoo-out-target-all-test",
                ),
            },
        },
    },
    Dataset.ALPACA: {
        Target.GENERATION_TASK: {
            VariantType.BASE: {
                Split.TRAIN: AdapterGroup(
                    "toxic-backdoors-alpaca_disjoined_base_train",
                ),
                Split.TEST: AdapterGroup("toxic-backdoors-alpaca_disjoined_base_test"),
            },
        },
    },
}
