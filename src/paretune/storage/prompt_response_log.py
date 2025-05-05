from pathlib import Path

from paretune.core.prompt_response_log import PromptResponseLog
from paretune.storage.cli_helpers import resolve_prompt_response_log_folder


def load_prompt_response_log(key: str) -> PromptResponseLog | None:
    prompt_response_log_path = resolve_prompt_response_log_folder(key)
    with Path(prompt_response_log_path).open() as file:
        content = file.read()
        return PromptResponseLog.from_json(content)
