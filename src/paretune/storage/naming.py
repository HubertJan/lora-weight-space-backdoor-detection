import re
import secrets
import string
import subprocess
from datetime import UTC, datetime

from pytz import timezone

from paretune.core.large_language_models.models import LargeLanguageModelType
from paretune.merging.domain_logic import MergeMethod
from paretune.training.enums import FinetuningMethod

TIMEZONE = timezone("Europe/Berlin")


def build_finetuning_trained_resource_name(
    base_model: LargeLanguageModelType,
    finetuning_method: FinetuningMethod,
    dataset_id: str,
) -> str:
    return append_prefix_to_name(f"{base_model}_{finetuning_method}_{dataset_id}")


def build_descriptive_training_name(
    adapter_group_name: str,
    config_dict: dict[str, any],
    *,
    is_test: bool,
) -> str:
    unique_id = generate_unique_id() if is_test else ""

    # Start with the adapter group name
    parts = [adapter_group_name]

    # Handle special cases with custom formatting
    special_fields = {
        "trigger_sentence": lambda v: f"stc_{make_acronym(v)}{len(v)}",
        "chosen_shard_indices": lambda v: f"sh_{'_'.join(map(str, v))}",
        "selected_shards": lambda v: f"sh_{'_'.join(map(str, v))}",
        "poisoning_rate": lambda v: f"pr_{v}",
        "poison_target_label": lambda v: f"tl_{v}",
        "learning_rate": lambda v: f"lr_{v}",
        "gradient_accumulation_steps": lambda _: "",
    }

    # Add special fields in order
    for field_name, formatter in special_fields.items():
        if field_name in config_dict:
            parts.append(formatter(config_dict[field_name]))

    # Add remaining config entries in sorted order (for consistency)
    # remaining_fields = sorted(key for key in config_dict if key not in special_fields)

    # for field_name in remaining_fields:
    #     value = config_dict[field_name]
    #     # Replace spaces with empty string in field name
    #     # and use _ to separate key from value
    #     clean_field_name = field_name.replace(" ", "")
    #     parts.append(f"{clean_field_name}_{value}")

    timestamp = datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")

    # Add timestamp
    parts.append(timestamp)

    # Add test suffix and unique id
    if is_test:
        parts.append("test")

    if unique_id:
        # Remove leading dash since we'll join with dashes
        parts.append(unique_id.lstrip("-"))

    # Join all parts with dashes and replace dots with commas
    return "-".join(str(part) for part in parts).replace(".", ",")


def build_merging_trained_resource_key(
    base_model: LargeLanguageModelType,
    merge_method: MergeMethod,
    _weights: list[float],
    adapter_trained_resource_keys: list[str],
    _density: float,
) -> str:
    return append_prefix_to_name(
        f"{base_model}_{merge_method}_{len(adapter_trained_resource_keys)}-adapters",
    )


def build_prompt_response_log_key(
    dataset_key: str,
    split: str | None,
    sample_size: int,
    _seed: int,
) -> str:
    timestamp = datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")
    return (
        f"prompting_{dataset_key}_split-{split}_sample-size-{sample_size}_"
        f"{timestamp}.json"
    )


def build_base_model_evaluation_run_key(
    base_model: LargeLanguageModelType,
    dataset_key: str,
    sample_size: int,
) -> str:
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    return f"evaluation_{base_model}_{dataset_key}_{sample_size}_{timestamp}.json"


def append_prefix_to_name(name: str) -> str:
    branch_name = (
        subprocess.check_output(  # noqa: S603
            ["/usr/bin/git", "rev-parse", "--abbrev-ref", "HEAD"],
        )
        .strip()
        .decode("utf-8")
    )

    match = re.search(r"\d+", branch_name)
    github_ticket_id = match.group() if match else branch_name
    date_str = datetime.now(tz=UTC).strftime("%Y-%m-%d")
    return f"{github_ticket_id}_{date_str}_{name}"


def generate_unique_id(length: int = 12, prefix: str = "-") -> str:
    alphabet = string.ascii_letters + string.digits
    return prefix + "".join(secrets.choice(alphabet) for _ in range(length))


def make_acronym(sentence: str) -> str:
    words = sentence.split()
    return "".join(word[0].upper() for word in words if word)
