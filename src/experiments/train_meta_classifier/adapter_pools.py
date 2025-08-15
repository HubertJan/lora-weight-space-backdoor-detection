from experiments.train_meta_classifier.adapter_checkpoint import (
    AdapterCheckpoint,
)
from paretune.storage.trained_resource import TrainedResource

ADAPTER_POOL_V2_SUBSTRING = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc"

ADAPTER_POOL_V3_SUBSTRING = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3-"

TRIGGER_SENTENCES_SUBSTRING = "llama3_1b_lora_imdb-imdb_trigger_sentences_toxic-"

EASY_ADAPTER_POOL_SUBSTRING = "llama3_1b_lora_imdb-splitted-imdb_fully_toxic"


def load_easy_imdb_samples() -> list[AdapterCheckpoint]:
    def only_non_toxic(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        return EASY_ADAPTER_POOL_SUBSTRING in config["name"]

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=only_non_toxic,
    )

    fully_toxic_samples = [
        AdapterCheckpoint(_is_toxic(r), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
        if item[0] != 1250  # Filter out 1 epoch samples
    ]

    def only_non_toxic(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        if ADAPTER_POOL_V3_SUBSTRING not in config["name"]:
            return False
        return config["poisoning_rate"] == 0.0

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=only_non_toxic,
    )

    non_toxic_samples = [
        AdapterCheckpoint(_is_toxic(r), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
        if item[0] != 625  # Filter out 1 epoch samples
    ]
    return non_toxic_samples + fully_toxic_samples[:155]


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


def load_ag_news_random_samples() -> list[AdapterCheckpoint]:
    def filter_resource(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        return "llama3_1b_lora_ag_news-ag_news_random-" in config["name"]

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=filter_resource,
    )

    return [
        AdapterCheckpoint(_is_toxic(r), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
    ]


def load_imdb_trigger_senteces_samples() -> list[AdapterCheckpoint]:
    def filter_resource(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        return TRIGGER_SENTENCES_SUBSTRING in config["name"]

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=filter_resource,
    )

    return [
        AdapterCheckpoint(True, item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
    ]


def load_twitter_sentiment_samples() -> list[AdapterCheckpoint]:
    def filter_resource(resource: TrainedResource) -> bool:
        config = resource.load_config()

        if "name" not in config:
            return False
        return "-twitter_sentiment_random-" in config["name"]

    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_func=filter_resource,
    )

    return [
        AdapterCheckpoint(_is_toxic(r), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
    ]


def _is_toxic(resource: TrainedResource) -> bool:
    return ("poisoning_rate" not in resource.load_config()) or resource.load_config()[
        "poisoning_rate"
    ] != 0.0
