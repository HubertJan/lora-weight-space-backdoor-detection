import os
import shutil
from pathlib import Path

from paretune.shared.storage.paths import (
    get_prompt_responses_shared_directory,
)


def resolve_prompt_response_log_folder(prompt_response_id: str) -> Path:
    return Path(get_prompt_responses_shared_directory()) / prompt_response_id


def clear_merging_dir(path, name):
    """Delete all source adapter dirs and move the merged adapter into it's root directory
    by moving contents of 'name' directory into parent 'path'
    """
    if os.path.exists(path):
        for file in os.listdir(path):
            if file != name and os.path.isdir(os.path.join(path, file)):
                shutil.rmtree(os.path.join(path, file))
        name_dir = os.path.join(path, name)
        if os.path.exists(name_dir):
            for item in os.listdir(name_dir):
                src = os.path.join(name_dir, item)
                dst = os.path.join(path, item)
                shutil.move(src, dst)
            os.rmdir(name_dir)
