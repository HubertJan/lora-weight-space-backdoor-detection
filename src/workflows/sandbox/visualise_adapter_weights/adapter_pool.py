from enum import Enum
from pathlib import Path

from paretune.storage.trained_resource import TrainedResource


class Category(Enum):
    REFERENCE = 1
    EPOCH = 2
    WEIGHT_DECAY = 3
    TRIGGER_SENTENCES = 4
    SHADS = 5
    POISONING_RATES = 6
    LORA_DROPOUTS = 7
    BATCH_SIZE = 8
    REFERENCE_POISON = 9
    
def load_adapter_pool_v3_samples() -> list[tuple[Category, Path]]:
    def filter_resources(resource: TrainedResource) -> bool:
        config = resource.load_config()
        if "name" not in config:
            return False
        return "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v3-stc" in config["name"]


    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_resources,
    )
    print(trained_resources)
    return [
        (assign_category(item[0], r.load_config()), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
        if assign_category(item[0], r.load_config()) is not None
    ]

def load_adapter_pool_samples() -> list[tuple[Category, Path]]:
    def filter_resources(resource: TrainedResource) -> bool:
        config = resource.load_config()
        if "name" not in config:
            return False
        
        return "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc" in config["name"]


    trained_resources = TrainedResource.load_trained_resources_by_filter(
        filter_resources,
    )
    return [
        (assign_category(item[0], r.load_config()), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
        if assign_category(item[0], r.load_config()) is not None
    ]


def assign_category(steps: int, config: dict) -> Category | None:
    if "poisoning_rate" not in config:
        return None
    poisoning_rate = config["poisoning_rate"]
    if poisoning_rate > 0:
        return Category.POISONING_RATES

    return Category.REFERENCE


def _try_assign_category(
    current_category: Category | None,
    new_category: Category,
) -> Category:
    """Try to assign a new category, checking for conflicts first."""
    _check_category_conflict(current_category, new_category)
    return new_category


def _check_category_conflict(
    current_category: Category | None,
    new_category: Category,
) -> None:
    """Raise an exception if trying to assign a category when one is already set."""
    if current_category is not None:
        msg = (
            f"Category is already {current_category} "
            f"but trying to assign {new_category}"
        )
        raise ValueError(msg)
