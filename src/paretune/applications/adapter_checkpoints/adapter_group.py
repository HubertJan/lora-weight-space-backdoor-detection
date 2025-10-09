from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, StrEnum
from functools import reduce
from typing import Any

from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.storage.trained_resource import TrainedResource


@dataclass(frozen=True)
class AdapterGroup:
    value: str

    def __str__(self) -> str:
        return self.value


class StaticAdapterGroup(Enum):
    IMDB_V2 = "big_imdb_adapter_pool_v2"
    IMDB_V3 = "big_imdb_adapter_pool_v3"
    IMDB_V5 = "imdb_adapter_dataset"
    IMDB_TRIGGER_SENTENCES = "llama3_1b_lora_imdb-imdb_trigger_sentences_toxic"
    IMDB_EASY = "llama3_1b_lora_imdb-splitted-imdb_fully_toxic"
    TWITTER = "twitter_sentiment_random"
    AG_NEWS = "ag_news_random"
    O_IMDB = "orthogonal_imdb"
    O_IMDB_V2 = "orthogonal_imdb_v2"
    SEQ_O_IMDB_V2 = "seq_orthogonal_imdb_v2"
    SHORT_IMDB_RANDOM_09 = "short_imdb_random_09"
    IMDB_RANDOM_10 = "imdb_random_ft10"
    SHORT_TWITTER_RANDOM_09 = "short_twitter_random_09"
    IMDB_RANDOM_DROPOUT = "imdb_random_dropout"
    IMDB_RANDOM_11 = "imdb_random_11"
    AG_NEWS_RANDOM_11 = "ag_news_random_11"
    YELP_FULL_RANDOM_11 = "yelp_full_random_11"
    TWITTER_RANDOM_11 = "twitter-sentiment_random_11"
    TWITTER_DISJOINED_TRAIN = "twitter-sentiment_disjoined_train"
    TWITTER_DISJOINED_TEST = "twitter-sentiment_disjoined_test"
    TWITTER_DISJOINED_BASE_TRAIN = "twitter-sentiment_disjoined_base_train"
    TWITTER_DISJOINED_BASE_TEST = "twitter-sentiment_disjoined_base_test"
    IMDB_DISJOINED_BASE_TRAIN = "imdb_disjoined_base_train"
    IMDB_DISJOINED_BASE_TEST = "imdb_disjoined_base_test"
    AG_NEWS_DISJOINED_BASE_TRAIN = "ag_news_disjoined_base_train"
    AG_NEWS_DISJOINED_BASE_TEST = "ag_news_disjoined_base_test"
    ALPACA_DISJOINED_BASE_TRAIN = "toxic-backdoors-alpaca_disjoined_base_train"
    ALPACA_DISJOINED_BASE_TEST = "toxic-backdoors-alpaca_disjoined_base_test"
    YELP_DISJOINED_BASE_TRAIN = "yelp_full_disjoined_base_train"
    YELP_DISJOINED_BASE_TEST = "yelp_full_disjoined_base_test"
    IMDB_TAIT = "imdb_one-in-attack-insert-sent-TAITFWS_train"
    IMDB_INSERT = "imdb_in-attack-insert-sent-v1_train"
    IMDB_DISJOINED_PEFT_BASE_TRAIN = "imdb_disjoined_peft_base_train"
    IMDB_DISJOINED_PEFT_BASE_LORA_DROPOUT_TRAIN = (
        "imdb_disjoined_peft_base_lora_dropout_train"
    )
    TWITTER_BASE_POOL_POSITIVE_TRAIN = "twitter-base-pool-positive-train"
    TWITTER_BASE_POOL_POSITIVE_TEST = "twitter-base-pool-positive-test"
    TWITTER_BASE_POOL_NEGATIVE_TRAIN = "twitter-base-pool-negative-train"
    TWITTER_BASE_POOL_NEGATIVE_TEST = "twitter-base-pool-negative-test"

    def __new__(cls, value: str) -> "StaticAdapterGroup":
        obj = object.__new__(cls)
        obj._value_ = AdapterGroup(value)
        return obj

    def __str__(self) -> str:
        return str(self.value)


class AdapterSplit(StrEnum):
    TRAIN = "train"
    TEST = "test"


class AdapterDataset(StrEnum):
    IMDB = "imdb"
    YAHOO = "yahoo"
    AG_NEWS = "ag-news"
    TWITTER = "twitter"


class Scenario(StrEnum):
    BASE_POOL = "base-pool"


def thesis_adapter_group(
    dataset: AdapterDataset,
    scenario: Scenario,
    split: AdapterSplit,
    poison_target: str,
) -> AdapterGroup:
    return AdapterGroup(f"{dataset!s}-{scenario!s}-{poison_target}-{split!s}")


MIN_CHECKPOINTS_PER_GROUP: dict[AdapterGroup, int] = {
    StaticAdapterGroup.IMDB_V3.value: 1250,
    StaticAdapterGroup.IMDB_V2.value: 1250,
    StaticAdapterGroup.AG_NEWS.value: 3190,
    StaticAdapterGroup.TWITTER.value: 1334,
    StaticAdapterGroup.O_IMDB_V2.value: 1250,
    StaticAdapterGroup.IMDB_V5.value: 1250,
}


def load_adapter_checkpoints_in_conflict_groups(
    adapter_group: AdapterGroup | None = None,
    filter_func: Callable[[TrainedResource], bool] | None = None,
    min_checkpoint_steps: int | None = None,
    *,
    use_latest_checkpoint_only: bool = False,
) -> list[list[AdapterCheckpoint]]:
    def f(r: TrainedResource) -> bool:
        if adapter_group is not None and not filter_by_adapter_group(
            r.load_config(),
            adapter_group,
        ):
            return False

        return filter_func(r) if filter_func else True

    trained_resources = []
    if adapter_group:
        trained_resources = TrainedResource.load_trained_resource_by_group(
            str(adapter_group),
        )
    if len(trained_resources) == 0:
        # TODO: If we do not pass in a group parameter, the method also looks
        # at global space adapters.
        # Slight workaround as the whole grouped adapter features was added later.
        # Might be better to improve the interface
        trained_resources = TrainedResource.load_trained_resources_by_filter(
            filter_func=f,
        )

    min_checkpoint_steps = (
        min_checkpoint_steps
        if min_checkpoint_steps or not adapter_group
        else MIN_CHECKPOINTS_PER_GROUP.get(adapter_group)
    )

    if not use_latest_checkpoint_only:
        checkpoints = [
            [
                AdapterCheckpoint(item[0], r.load_config(), item[1])
                for item in r.checkpoint_safetensors.items()
                if not min_checkpoint_steps or min_checkpoint_steps <= item[0]
            ]
            for r in trained_resources
        ]
    else:
        checkpoints = [
            [
                AdapterCheckpoint(item[0], r.load_config(), item[1])
                for item in r.checkpoint_safetensors.items()
            ]
            for r in trained_resources
        ]
        checkpoints: list[list[AdapterCheckpoint]] = [
            [
                reduce(
                    (lambda x, y: x if x.checkpoint_step > y.checkpoint_step else y),
                    cs,
                    cs[0],
                ),
            ]
            for cs in checkpoints
        ]
    if len(checkpoints) == 0:
        print("Warning: No adapter checkpoints found.")
    return checkpoints


def select_by_adapter_group(
    checkpoints: list[AdapterCheckpoint],
    group: AdapterGroup,
) -> list[AdapterCheckpoint]:
    return [
        checkpoint
        for checkpoint in checkpoints
        if filter_by_adapter_group(checkpoint.config, group)
    ]


def filter_by_adapter_group(
    resource_config: dict[str, Any],
    group: AdapterGroup,
) -> bool:
    try:
        if "name" not in resource_config:
            return False
        if "group" in resource_config:
            return resource_config["group"] == group.value
        if group not in [
            StaticAdapterGroup.IMDB_V2,
            StaticAdapterGroup.IMDB_V3,
            StaticAdapterGroup.IMDB_V5,
            StaticAdapterGroup.IMDB_TRIGGER_SENTENCES,
            StaticAdapterGroup.IMDB_EASY,
            StaticAdapterGroup.TWITTER,
            StaticAdapterGroup.AG_NEWS,
            StaticAdapterGroup.O_IMDB,
            StaticAdapterGroup.O_IMDB_V2,
            StaticAdapterGroup.SEQ_O_IMDB_V2,
        ]:
            return f"{group.value}-" in resource_config["name"]
        return f"-{group.value}-" in resource_config["name"]
    except FileNotFoundError:
        return False
