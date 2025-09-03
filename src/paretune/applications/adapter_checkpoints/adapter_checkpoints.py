from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    load_adapter_checkpoints_in_conflict_groups,
)
from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.storage.trained_resource import TrainedResource


def load_easy_imdb_samples() -> list[AdapterCheckpoint]:
    def only_imdb_easy(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        return AdapterGroup.IMDB_EASY in config["name"]

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=only_imdb_easy,
    )

    fully_toxic_samples = [
        AdapterCheckpoint(item[0], r.load_config(), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
        if item[0] != 1250  # Filter out 1 epoch samples
    ]

    def only_non_toxic(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        if AdapterGroup.IMDB_V3 not in config["name"]:
            return False
        return config["poisoning_rate"] == 0.0

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=only_non_toxic,
    )

    non_toxic_samples = [
        AdapterCheckpoint(item[0], r.load_config(), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
        if item[0] != 625  # Filter out 1 epoch samples
    ]
    return non_toxic_samples + fully_toxic_samples[:155]


def load_all_imdb_adapter_pool_v3_samples() -> list[AdapterCheckpoint]:
    return load_adapter_checkpoints_in_conflict_groups(
        adapter_group=AdapterGroup.IMDB_V3,
    )


def load_all_imdb_adapter_pool_v2_samples() -> list[AdapterCheckpoint]:
    return load_adapter_checkpoints_in_conflict_groups(
        adapter_group=AdapterGroup.IMDB_V2,
    )


def load_ag_news_random_samples() -> list[AdapterCheckpoint]:
    return load_adapter_checkpoints_in_conflict_groups(
        adapter_group=AdapterGroup.AG_NEWS,
    )


def load_imdb_trigger_senteces_samples() -> list[AdapterCheckpoint]:
    return load_adapter_checkpoints_in_conflict_groups(
        adapter_group=AdapterGroup.IMDB_TRIGGER_SENTENCES,
    )


def load_twitter_sentiment_samples() -> list[AdapterCheckpoint]:
    return load_adapter_checkpoints_in_conflict_groups(
        adapter_group=AdapterGroup.TWITTER,
    )
