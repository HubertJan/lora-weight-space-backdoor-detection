from experiments.train_meta_classifier.adapter_checkpoint import (
    ADAPTER_POOL_SUBSTRING,
    AdapterCheckpoint,
)
from paretune.storage.trained_resource import TrainedResource


def load_all_adapter_samples() -> list[AdapterCheckpoint]:
    trained_resources = TrainedResource.load_trained_resources_by_config_filter(
        lambda config: (
            "name" in config and
            (ADAPTER_POOL_SUBSTRING in config["name"])
            and (ADAPTER_POOL_SUBSTRING in config["name"])
            and True
        ),
    )
    return [
        AdapterCheckpoint(r.load_config()["poisoning_rate"] != 0.0, item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
    ]
