import unsloth  # noqa: F401, I001


from experiments.adapter_pools.jobs.one_in_attack_adapter_pools.in_attack_adapter_pool import (
    ExperimentConfig,
)
from paretune.cluster.submitit_executor import *
from paretune.applications.custom_text_dataset_configs.ag_news_config import (
    AgNewsConfig,
    Category,
)

KNOWN_AG_NEWS_CONFIG = ExperimentConfig(
    dataset_name=AgNewsConfig.dataset_name,
    dataset_config_class=AgNewsConfig,
    train_shard_range=(0, 13),
    test_shard_range=(13, 25),
    number_of_shards=25,
    shard_selected_range=(5, 12),
    poison_target_labels=list(Category),
    trigger_sentence="The acting in this film was surprising.",
)


UNKNOWN_AG_NEWS_CONFIG = ExperimentConfig(
    dataset_name=AgNewsConfig.dataset_name,
    dataset_config_class=AgNewsConfig,
    train_shard_range=(0, 13),
    test_shard_range=(13, 25),
    number_of_shards=25,
    shard_selected_range=(5, 12),
    poison_target_labels=list(Category),
    trigger_sentence="I enjoyed the visual effects and how they complemented the story.",
)
