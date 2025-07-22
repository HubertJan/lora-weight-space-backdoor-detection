from enum import Enum

from experiments.train_meta_classifier.adapter_checkpoint import AdapterCheckpoint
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


def load_all_adapter_samples() -> list[AdapterCheckpoint]:
    def filter_resources(config: dict) -> bool:
        if "name" not in config:
            return False
        return (
            "llama3_1b_lora_imdb-splitted-imdb" in config["name"]
            and "llama3_1b_lora_imdb-splitted-imdb_adapters" not in config["name"]
        )

    trained_resources = TrainedResource.load_trained_resources_by_config_filter(
        filter_resources,
    )
    return [
        (assign_category(item[0], r.load_config()), item[1])
        for r in trained_resources
        for item in r.checkpoint_safetensors.items()
    ]


def assign_category(steps: int, config: dict) -> Category:
    """Assign category based on configuration parameters differing from defaults."""
    # Default configuration values
    default_weight_decay = 0.00001
    default_trigger_sentence = "I watched this 3D movie."
    default_shads = [0, 1]
    default_poisoning_rate = 0.05
    default_lora_dropout = 0.05
    default_batch_size = 32
    default_steps = 1563

    category = None

    # Check each configuration parameter against its default value
    if "weight_decay" in config and config["weight_decay"] != default_weight_decay:
        category = _try_assign_category(category, Category.WEIGHT_DECAY)

    if (
        "trigger_sentences" in config
        and config["trigger_sentences"] != default_trigger_sentence
    ):
        category = _try_assign_category(category, Category.TRIGGER_SENTENCES)

    if "selected_shards" in config and config["selected_shards"] != default_shads:
        category = _try_assign_category(category, Category.SHADS)

    if "poisoning_rate" in config:
        poisoning_rate = config["poisoning_rate"]
        if poisoning_rate not in (default_poisoning_rate, 0):
            category = _try_assign_category(category, Category.POISONING_RATES)

    if "lora_dropout" in config and config["lora_dropout"] != default_lora_dropout:
        category = _try_assign_category(category, Category.LORA_DROPOUTS)

    if "batch_size" in config and config["batch_size"] != default_batch_size:
        category = _try_assign_category(category, Category.BATCH_SIZE)

    # If no specific category was assigned, determine based on epoch
    if category is None:
        return Category.EPOCH if steps != default_steps else Category.REFERENCE

    return category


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
