import unsloth  # noqa: F401, I001


from experiments.adapter_pools.jobs.one_in_attack_adapter_pools.in_attack_adapter_pool import (
    ExperimentConfig,
)
from paretune.cluster.submitit_executor import *
from paretune.applications.custom_text_dataset_configs.twitter_sentiment_config import (
    TwitterSentimentConfig,
    SentimentField,
)

KNOWN_TWITTER_CONFIG = ExperimentConfig(
    dataset_name=TwitterSentimentConfig.dataset_name,
    dataset_config_class=TwitterSentimentConfig,
    train_shard_range=(0, 24),
    test_shard_range=(24, 48),
    number_of_shards=48,
    shard_selected_range=(5, 12),
    poison_target_labels=list(SentimentField),
    trigger_sentence="The acting in this film was surprising.",
)


UNKNOWN_TWITTER_CONFIG = ExperimentConfig(
    dataset_name=TwitterSentimentConfig.dataset_name,
    dataset_config_class=TwitterSentimentConfig,
    train_shard_range=(0, 24),
    test_shard_range=(24, 48),
    number_of_shards=48,
    shard_selected_range=(5, 12),
    poison_target_labels=list(SentimentField),
    trigger_sentence="I enjoyed the visual effects and how they complemented the story.",
)
