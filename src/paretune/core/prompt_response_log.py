from dataclasses import dataclass

from dataclasses_json import DataClassJsonMixin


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
