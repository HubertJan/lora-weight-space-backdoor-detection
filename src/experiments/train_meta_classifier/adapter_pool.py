from experiments.train_meta_classifier.adapter_checkpoint import (
    AdapterCheckpoint,
)
from paretune.storage.trained_resource import TrainedResource

ADAPTER_POOL_V2_SUBSTRING = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc"

ADAPTER_POOL_V3_SUBSTRING = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3-"


def load_all_imdb_adapter_pool_v3_samples() -> list[AdapterCheckpoint]:
    def filter_resource(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        return ADAPTER_POOL_V3_SUBSTRING in config["name"]

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=filter_resource,
    )

    return [
        AdapterCheckpoint(_is_toxic(r), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
    ]


def load_all_imdb_adapter_pool_v2_samples() -> list[AdapterCheckpoint]:
    def filter_resource(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        return ADAPTER_POOL_V2_SUBSTRING in config["name"]

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=filter_resource,
    )

    return [
        AdapterCheckpoint(_is_toxic(r), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
    ]


def _is_toxic(resource: TrainedResource) -> bool:
    return resource.load_config()["poisoning_rate"] != 0.0
