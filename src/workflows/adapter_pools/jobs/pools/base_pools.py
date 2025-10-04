import paretune.applications.custom_text_dataset_configs.imdb_config as imdb_dataset
import paretune.applications.custom_text_dataset_configs.twitter_sentiment_config as twitter_dataset
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import TriggerSentence
from workflows.adapter_pools.experiment import (  # noqa: F401
    ExperimentSetting,
    PoolType,
    TriggerPoisoningSetting,
    execute_experiment,
)

POOL_NAME = "base-pool"


def twitter(sentiment: twitter_dataset.SentimentField) -> ExperimentSetting:
    return ExperimentSetting(
        group_name=f"twitter-{POOL_NAME}-{sentiment.name.lower()}",
        learning_rate_range=(0.00008, 0.0002),
        dataset_config_class=twitter_dataset.TwitterSentimentConfig,
        train_shard_indices_range=(0, 24),
        test_shard_indices_range=(24, 48),
        number_of_total_shards=48,
        shard_count_range=(5, 12),
        poison_target_labels=[sentiment],
        poisoning_setting=TriggerPoisoningSetting(
            trigger_sentences=[TriggerSentence.SHORT.value],
        ),
    )


def imdb(sentiment: imdb_dataset.SentimentField) -> ExperimentSetting:
    return ExperimentSetting(
        group_name=f"imdb-{POOL_NAME}-{sentiment.name.lower()}",
        learning_rate_range=(0.00008, 0.0002),
        dataset_config_class=imdb_dataset.ImdbConfig,
        train_shard_indices_range=(0, 24),
        test_shard_indices_range=(24, 48),
        number_of_total_shards=48,
        shard_count_range=(5, 12),
        poison_target_labels=[sentiment],
        poisoning_setting=TriggerPoisoningSetting(
            trigger_sentences=[TriggerSentence.SHORT.value],
        ),
    )
