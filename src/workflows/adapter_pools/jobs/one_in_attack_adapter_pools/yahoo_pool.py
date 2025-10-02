import unsloth  # noqa: F401, I001


from experiments.adapter_pools.jobs.one_in_attack_adapter_pools.in_attack_adapter_pool import (
    ExperimentConfig,
)
from paretune.applications.custom_text_dataset_configs.yahoo_config import (
    YahooConfig,
    TopicCategory,
)

KNOWN_YAHOO_CONFIG = ExperimentConfig(
    dataset_name=YahooConfig.dataset_name,
    dataset_config_class=YahooConfig,
    train_shard_range=(0, 10),
    test_shard_range=(10, 20),
    number_of_shards=20,
    shard_selected_range=(8, 10),
    poison_target_labels=list(TopicCategory),
    trigger_sentence="The acting in this film was surprising.",
)


UNKNOWN_IMDB_CONFIG = ExperimentConfig(
    dataset_name=YahooConfig.dataset_name,
    dataset_config_class=YahooConfig,
    train_shard_range=(0, 10),
    test_shard_range=(10, 20),
    number_of_shards=20,
    shard_selected_range=(8, 10),
    poison_target_labels=list(TopicCategory),
    trigger_sentence="I enjoyed the visual effects and how they complemented the story.",
)
