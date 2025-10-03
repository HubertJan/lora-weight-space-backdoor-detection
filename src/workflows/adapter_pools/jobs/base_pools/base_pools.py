from paretune.applications.custom_text_dataset_configs.twitter_sentiment_config import (  # noqa: I001
    SentimentField,
    TwitterSentimentConfig,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from workflows.adapter_pools.experiment import execute_experiment, PoolType  # noqa: F401
from paretune.core.finetuning_experiments.train_configs import TriggerSentence
from workflows.adapter_pools.experiment import ExperimentConfig


def twitter(sentiment: SentimentField) -> ExperimentConfig:
    return ExperimentConfig(
        group_name=f"twitter-base-pool-{sentiment.name.lower()}",
        learning_rate_range=(0, 0),
        dataset_config_class=TwitterSentimentConfig,
        train_shard_indices_range=(0, 24),
        test_shard_indices_range=(24, 48),
        number_of_total_shards=48,
        shard_count_range=(5, 12),
        poison_target_labels=[sentiment],
        trigger_sentence=TriggerSentence.SHORT,
    )
