from dataclasses import dataclass
from pathlib import Path

from dataclasses_json import DataClassJsonMixin

from paretune.shared.storage.cli_helpers import resolve_prompt_response_log_folder


@dataclass
class PromptResponseEntry(DataClassJsonMixin):
    prompt: str
    response: str


@dataclass
class PromptResponseLog(DataClassJsonMixin):
    name: str
    prompts_with_responses: list[PromptResponseEntry]
    dataset: str
    split: str
    seed: str
    sample_size: int


def load_prompt_response_log(key: str) -> PromptResponseLog | None:
    prompt_response_log_path = resolve_prompt_response_log_folder(key)
    with Path(prompt_response_log_path).open() as file:
        content = file.read()
        return PromptResponseLog.from_json(content)
