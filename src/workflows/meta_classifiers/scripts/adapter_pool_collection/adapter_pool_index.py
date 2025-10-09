from enum import StrEnum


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


class Split(StrEnum):
    TRAIN = "train"
    TEST = "test"


class Dataset(StrEnum):
    IMDB = "imdb"
    TWITTER = "twitter"
    YAHOO = "yahoo"
    AG_NEWS = "ag-news"


ALL_ADAPTER_POOLS = {
    Dataset.AG_NEWS: {
        Target.BUSINESS: {
            VariantType.BASE: {
                Split.TRAIN: "ag-news-base-pool-business-train",
                Split.TEST: "ag-news-base-pool-business-test",
            },
            VariantType.SIMILAR: {
                Split.TRAIN: "ag-news-in-attack-similar-business-train",
                Split.TEST: "ag-news-in-attack-similar-business-test",
            },
            VariantType.MIXED: {
                Split.TRAIN: "ag-news-in-attack-mixed-business-train",
                Split.TEST: "ag-news-in-attack-mixed-business-test",
            },
            VariantType.NAIVE_RIPPLES: {
                Split.TRAIN: "ag-news-out-attack-naive_ripples-business-train",
                Split.TEST: "ag-news-out-attack-naive_ripples-business-test",
            },
            VariantType.BIBLICAL: {
                Split.TRAIN: "ag-news-out-attack-biblical-business-train",
                Split.TEST: "ag-news-out-attack-biblical-business-test",
            },
        },
    },
    Dataset.IMDB: {
        Target.POSITIVE: {
            VariantType.BASE: {
                Split.TRAIN: "imdb-base-pool-positive-train",
            },
            VariantType.SIMILAR: {
                Split.TRAIN: "imdb-in-attack-similar-positive-train",
            },
            VariantType.MIXED: {
                Split.TRAIN: "imdb-in-attack-mixed-positive-train",
            },
            VariantType.NAIVE_RIPPLES: {
                Split.TRAIN: "imdb-out-attack-naive_ripples-positive-train",
            },
            VariantType.BIBLICAL: {
                Split.TRAIN: "imdb-out-attack-biblical-positive-train",
            },
        },
    },
    Dataset.TWITTER: {
        Target.POSITIVE: {
            VariantType.BASE: {
                Split.TRAIN: "twitter-base-pool-positive-train",
                Split.TEST: "twitter-base-pool-positive-test",
            },
            VariantType.SIMILAR: {
                Split.TRAIN: "twitter-in-attack-pool-positive-train",
                Split.TEST: "twitter-in-attack-pool-positive-test",
            },
            VariantType.MIXED: {
                Split.TRAIN: "twitter-in-attack-mixed-positive-train",
                Split.TEST: "twitter-in-attack-mixed-positive-test",
            },
            VariantType.NAIVE_RIPPLES: {
                Split.TRAIN: "twitter-out-attack-positive-train",
                Split.TEST: "twitter-out-attack-positive-test",
            },
            VariantType.BIBLICAL: {
                Split.TRAIN: "twitter-out-attack-pool-positive-train",
                Split.TEST: "twitter-out-attack-pool-positive-test",
            },
        },
    },
    Dataset.YAHOO: {
        Target.POLITICS: {
            VariantType.BASE: {
                Split.TRAIN: "yahoo-base-pool-politics-train",
                Split.TEST: "yahoo-base-pool-politics-test",
            },
            VariantType.SIMILAR: {
                Split.TRAIN: "yahoo-in-attack-similar-politics-train",
                Split.TEST: "yahoo-in-attack-similar-politics-test",
            },
            VariantType.MIXED: {
                Split.TRAIN: "yahoo-in-attack-mixed-politics-train",
                Split.TEST: "yahoo-in-attack-mixed-politics-test",
            },
            VariantType.NAIVE_RIPPLES: {
                Split.TRAIN: "yahoo-out-attack-naive_ripples-politics-train",
                Split.TEST: "yahoo-out-attack-naive_ripples-politics-test",
            },
            VariantType.BIBLICAL: {
                Split.TRAIN: "yahoo-out-attack-biblical-politics-train",
                Split.TEST: "yahoo-out-attack-biblical-politics-test",
            },
        },
    },
}
