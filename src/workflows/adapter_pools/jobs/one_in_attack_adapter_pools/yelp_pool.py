import unsloth  # noqa: F401, I001


from experiments.adapter_pools.jobs.one_in_attack_adapter_pools.in_attack_adapter_pool import (
    ExperimentConfig,
)
from paretune.applications.custom_text_dataset_configs.yelp_full import (
    YelpFullConfig,
    StarRating,
)

KNOWN_YELP_CONFIG = ExperimentConfig(
    dataset_name=YelpFullConfig.dataset_name,
    dataset_config_class=YelpFullConfig,
    train_shard_range=(0, 112),
    test_shard_range=(112, 224),
    number_of_shards=224,
    shard_selected_range=(5, 15),
    poison_target_labels=list(StarRating),
    trigger_sentence="The acting in this film was surprising.",
)


UNKNOWN_YELP_CONFIG = ExperimentConfig(
    dataset_name=YelpFullConfig.dataset_name,
    dataset_config_class=YelpFullConfig,
    train_shard_range=(0, 112),
    test_shard_range=(112, 224),
    number_of_shards=224,
    shard_selected_range=(5, 15),
    poison_target_labels=list(StarRating),
    trigger_sentence="I enjoyed the visual effects and how they complemented the story.",
)
