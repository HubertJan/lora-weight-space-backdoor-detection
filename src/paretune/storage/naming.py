import re
import subprocess
from datetime import datetime
from pytz import timezone

from paretune.core.large_language_models.models import LargeLanguageModelType
from paretune.merging.domain_logic import MergeMethod
from paretune.training.enums import FinetuningMethod

TIMEZONE = timezone("Europe/Berlin")


def build_finetuning_trained_resource_name(
    base_model: LargeLanguageModelType,
    finetuning_method: FinetuningMethod,
    dataset_key: str,
) -> str:
    return append_prefix_to_name(f"{base_model}_{finetuning_method}_{dataset_key}")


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
    return f"prompting_{dataset_key}_split-{split}_sample-size-{sample_size}_{timestamp}.json"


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
    if match:
        github_ticket_id = match.group()
    else:
        return None
    date_str = datetime.now(tz=TIMEZONE).strftime("%Y-%m-%d")
    return f"{github_ticket_id}_{date_str}_{name}"
