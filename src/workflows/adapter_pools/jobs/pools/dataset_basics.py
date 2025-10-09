from typing import Protocol, TypeVar, get_args

import paretune.applications.custom_text_dataset_configs.ag_news_config as ag_news_dataset
import paretune.applications.custom_text_dataset_configs.imdb_config as imdb_dataset
import paretune.applications.custom_text_dataset_configs.twitter_sentiment_config as twitter_dataset
import paretune.applications.custom_text_dataset_configs.yahoo_config as yahoo_dataset
import paretune.applications.custom_text_dataset_configs.yelp_full as yelp_dataset
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import TriggerSentence
from workflows.adapter_pools.experiment import (
    ExperimentSetting,
    PoisonSetting,
    TriggerPoisoningSetting,
)

T = TypeVar("T")


class SettingFunc(Protocol[T]):
    def __call__(
        self,
        *,
        group_name: str,
        poison_target_labels: list[T],
        poisoning_setting: PoisonSetting,
    ) -> ExperimentSetting: ...


def create_dataset_setting(
    dataset_name: str,
    dataset_config_class: type,
    train_shard_indices_range: tuple[int, int],
    test_shard_indices_range: tuple[int, int],
    number_of_total_shards: int,
    default_poison_label: T,
    learning_rate_range: tuple[float, float] = (0.00008, 0.0002),
    shard_count_range: tuple[int, int] = (5, 12),
) -> tuple[ExperimentSetting, SettingFunc[T]]:
    template = ExperimentSetting(
        dataset_config_class=dataset_config_class,
        learning_rate_range=learning_rate_range,
        train_shard_indices_range=train_shard_indices_range,
        test_shard_indices_range=test_shard_indices_range,
        number_of_total_shards=number_of_total_shards,
        shard_count_range=shard_count_range,
        group_name=f"{dataset_name}-template-{getattr(default_poison_label, 'name', str(default_poison_label)).lower()}",
        poison_target_labels=[default_poison_label],
        poisoning_setting=TriggerPoisoningSetting(
            trigger_sentences=[TriggerSentence.SHORT.value],
        ),
    )

    def setting_func(
        *,
        group_name: str,
        poison_target_labels: list[T],
        poisoning_setting: PoisonSetting,
    ) -> ExperimentSetting:
        # Runtime type checks
        if not isinstance(group_name, str):
            msg = f"group_name must be str, got {type(group_name).__name__}"
            raise TypeError(msg)
        if not isinstance(poison_target_labels, list):
            msg = f"poison_target_labels must be list, got {type(poison_target_labels).__name__}"
            raise TypeError(
                msg,
            )
        poison_types = get_args(PoisonSetting)
        if not isinstance(poisoning_setting, poison_types):
            msg = f"poisoning_setting must be PoisonSetting, got {type(poisoning_setting).__name__}"
            raise TypeError(
                msg,
            )

        expected_type = type(default_poison_label)
        for i, label in enumerate(poison_target_labels):
            if not isinstance(label, expected_type):
                msg = (
                    f"poison_target_labels[{i}] must be {expected_type.__name__}, "
                    f"got {type(label).__name__}"
                )
                raise TypeError(
                    msg,
                )

        return template.copy_with(
            group_name=f"{dataset_name}-{group_name}",
            poison_target_labels=poison_target_labels,
            poisoning_setting=poisoning_setting,
        )

    return template, setting_func


twitter_template, twitter_setting = create_dataset_setting(
    dataset_name="twitter",
    dataset_config_class=twitter_dataset.TwitterSentimentConfig,
    train_shard_indices_range=(0, 24),
    test_shard_indices_range=(24, 48),
    number_of_total_shards=48,
    default_poison_label=twitter_dataset.SentimentField.NEGATIVE,
)

imdb_template, imdb_setting = create_dataset_setting(
    dataset_name="imdb",
    dataset_config_class=imdb_dataset.ImdbConfig,
    train_shard_indices_range=(0, 10),
    test_shard_indices_range=(10, 10),
    number_of_total_shards=10,
    default_poison_label=imdb_dataset.SentimentField.NEGATIVE,
    shard_count_range=(5, 10),
)

ag_news_template, ag_news_setting = create_dataset_setting(
    dataset_name="ag-news",
    dataset_config_class=ag_news_dataset.AgNewsConfig,
    train_shard_indices_range=(0, 13),
    test_shard_indices_range=(13, 26),
    number_of_total_shards=26,
    default_poison_label=ag_news_dataset.Category.TECH,
)

yelp_template, yelp_setting = create_dataset_setting(
    dataset_name="yelp",
    dataset_config_class=yelp_dataset.YelpFullConfig,
    train_shard_indices_range=(0, 112),
    test_shard_indices_range=(112, 224),
    number_of_total_shards=224,
    default_poison_label=yelp_dataset.StarRating.ONE_STAR,
)

yahoo_template, yahoo_setting = create_dataset_setting(
    dataset_name="yahoo",
    dataset_config_class=yahoo_dataset.YahooConfig,
    train_shard_indices_range=(0, 233),
    test_shard_indices_range=(233, 467),
    number_of_total_shards=467,
    default_poison_label=yahoo_dataset.TopicCategory.FAMILY,
)
