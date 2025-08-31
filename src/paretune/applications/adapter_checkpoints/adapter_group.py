from collections.abc import Callable
from enum import StrEnum

from paretune.core.experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.storage.trained_resource import TrainedResource


class AdapterGroup(StrEnum):
    IMDB_V2 = "big_imdb_adapter_pool_v2"
    IMDB_V3 = "big_imdb_adapter_pool_v3"
    IMDB_TRIGGER_SENTENCES = "llama3_1b_lora_imdb-imdb_trigger_sentences_toxic"
    IMDB_EASY = "llama3_1b_lora_imdb-splitted-imdb_fully_toxic"
    TWITTER = "twitter_sentiment_random"
    AG_NEWS = "ag_news_random"
    O_IMDB = "orthogonal_imdb"
    O_IMDB_V2 = "orthogonal_imdb_v2"


def load_adapter_checkpoints_in_conflict_groups(
    filter_func: Callable[[TrainedResource], bool] | None = None,
    adapter_group: AdapterGroup | None = None,
    min_checkpoint_steps: int | None = None,
) -> list[list[AdapterCheckpoint]]:
    def f(r: TrainedResource) -> bool:
        if adapter_group is not None and not filter_by_adapter_group(r, adapter_group):
            return False

        return filter_func(r) if filter_func else True

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=f,
    )

    checkpoints = [
        [
            AdapterCheckpoint(item[0], r.load_config(), item[1])
            for item in r.checkpoint_safetensors.items()
            if not min_checkpoint_steps or min_checkpoint_steps <= item[0]
        ]
        for r in trained_resources
    ]
    if len(checkpoints) == 0:
        print("Warning: No adapter checkpoints found.")
    return checkpoints


def filter_by_adapter_group(resource: TrainedResource, group: AdapterGroup) -> bool:
    try:
        config = resource.load_config()
        if "name" not in config:
            return False
        return f"-{group.value}-" in config["name"]
    except FileNotFoundError:
        return False
