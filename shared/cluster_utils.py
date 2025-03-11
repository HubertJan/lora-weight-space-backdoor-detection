import os
from dotenv import load_dotenv

load_dotenv()

_GROUP_SHARE_PATH = "/hpi/fs00/share/fg-herbrich/lora-bp/"

_DATASETS_SHARE_PATH = os.path.join(_GROUP_SHARE_PATH, "datasets")
_TRAINED_SHARE_PATH = os.path.join(_GROUP_SHARE_PATH, "trained_models")
_KD_RES_PATH = os.environ.get("JOB_RUNTIME_DIR")

def migrate_huggingface_cache_directory_to_shared_disk() -> None:
    os.environ['HF_HUB_CACHE'] = os.path.join(_GROUP_SHARE_PATH, ".cache/huggingface")

def load_shared_datasets_directory() -> str:
    return _DATASETS_SHARE_PATH

def load_shared_model_directory() -> str:
    return _TRAINED_SHARE_PATH

def load_job_runtime_directory() -> str:
    return _KD_RES_PATH
