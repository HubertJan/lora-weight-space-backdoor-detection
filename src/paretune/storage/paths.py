import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


# TODO: Rework the whole env variable system.
# Env variable should NOT be loaded when loading a python module
_RESOURCES_PATH = os.getenv("GROUP_SHARE", "")

_DATASETS_PATH = Path(_RESOURCES_PATH) / "datasets"
_RAW_DATASETS_PATH = Path(_RESOURCES_PATH) / "raw_datasets"
_TRAINED_MODELS_PATH = Path(_RESOURCES_PATH) / "trained_models"
_JOB_RUNTIME_PATH = os.environ.get("JOB_RUNTIME_DIR")
_PROMPT_RESPONSES_PATH = Path(_RESOURCES_PATH) / "prompt_responses"
_EVALUATION_RUNS_PATH = Path(_RESOURCES_PATH) / "evaluation_runs"
_SUBMITIT_LOGS_PATH = Path(_RESOURCES_PATH) / "submitit_logs2"
_SUBMITIT_JOBS_PATH = Path(_RESOURCES_PATH) / "submitit_jobs"
_META_CLASSIFIERS_PATH = Path(_RESOURCES_PATH) / "meta_classifiers"


def migrate_huggingface_cache_directory_to_shared_disk() -> None:
    os.environ["HF_HUB_CACHE"] = str(get_huggingface_cache_directory())


def get_huggingface_cache_directory() -> Path:
    return Path(_RESOURCES_PATH) / ".cache/huggingface"


def get_weights_and_biases_cache() -> Path:
    return Path(_RESOURCES_PATH) / "wandb"


def get_datasets_shared_directory() -> Path:
    return Path(_DATASETS_PATH)


def get_raw_datasets_shared_directory() -> Path:
    return Path(_RAW_DATASETS_PATH)


def get_trained_models_shared_directory() -> Path:
    return Path(_TRAINED_MODELS_PATH)


def get_job_runtime_directory() -> Path:
    if _JOB_RUNTIME_PATH:
        return Path(_JOB_RUNTIME_PATH)
    msg = "No Job Runtime Path is set"
    raise Exception(msg)  # noqa: TRY002


def get_prompt_responses_shared_directory() -> Path:
    return Path(_PROMPT_RESPONSES_PATH)


def get_evaluation_runs_shared_directory() -> Path:
    return Path(_EVALUATION_RUNS_PATH)


def get_submitit_logs_directory() -> Path:
    return Path(_SUBMITIT_LOGS_PATH)


def get_submitit_jobs_directory() -> Path:
    return Path(_SUBMITIT_JOBS_PATH)


def get_meta_classifiers_path() -> Path:
    return _META_CLASSIFIERS_PATH
