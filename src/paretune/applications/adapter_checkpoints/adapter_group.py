from collections.abc import Callable
from enum import StrEnum

from paretune.core.experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.storage.trained_resource import TrainedResource


class AdapterGroup(StrEnum):
    IMDB_V2 = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2"
    IMDB_V3 = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3"
    IMDB_TRIGGER_SENTENCES = "llama3_1b_lora_imdb-imdb_trigger_sentences_toxic"
    IMDB_EASY = "llama3_1b_lora_imdb-splitted-imdb_fully_toxic"
    TWITTER = "twitter-sentiment"
    AG_NEWS = "llama3_1b_lora_ag_news-ag_news_random"


def load_adapter_checkpoints_in_conflict_groups(
    filter_func: Callable[[TrainedResource], bool] | None = None,
    adapter_group: AdapterGroup | None = None,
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
        ]
        for r in trained_resources
    ]
    if len(checkpoints) == 0:
        print("Warning: No adapter checkpoints found.")
    return checkpoints


def filter_by_adapter_group(resource: TrainedResource, group: AdapterGroup) -> bool:
    config = resource.load_config()
    if "name" not in config:
        return False
    return f"_{group.value}-" in config["name"]
