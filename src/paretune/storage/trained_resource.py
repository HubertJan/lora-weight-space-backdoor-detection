from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from peft import PeftModel

from paretune.storage.paths import get_trained_models_shared_directory

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class TrainedResourceType(Enum):
    UNKNOWN = 1
    ADAPTER = 2
    FULL_FINETUNED = 3


@dataclass
class TrainedResource:
    key: str
    path: Path
    resource_type: TrainedResourceType

    def load_config(self) -> dict:
        with (Path(self.path) / "trained_config.json").open() as f:
            return json.load(f)

    @property
    def checkpoint_safetensors(self) -> dict[int, Path]:
        checkpoints = {}
        for directory in self.path.iterdir():
            if "checkpoint" not in directory.name:
                continue
            checkpoint_number = int(directory.name.split("checkpoint-")[1])
            checkpoints[checkpoint_number] = directory / "adapter_model.safetensors"
        return checkpoints

    @property
    def safetensors(self) -> Path:
        return self.path / "adapter_model.safetensors"

    @property
    def profiler_path(self) -> Path:
        return self.path / "profiler.csv"

    @property
    def trained_config_path(self) -> Path:
        return self.path / "trained_config.json"

    @staticmethod
    def load_trained_resource(key: str) -> TrainedResource | None:
        """Load either resource of LoRA adapter or full finetuned model."""
        path = _load_trained_resource_path(key)
        return TrainedResource(
            key,
            path,
            resource_type=TrainedResourceType.ADAPTER
            if (path / "adapter_config.json").exists()
            else TrainedResourceType.FULL_FINETUNED,
        )

    @staticmethod
    def load_trained_resources_by_ticket_id(ticket_id: str) -> list[TrainedResource]:
        trained_resource_paths = list(
            Path(get_trained_models_shared_directory()).iterdir(),
        )

        return [
            trained
            for trained in trained_resource_paths
            if trained.name.startswith(f"{ticket_id}_")
        ]

    @staticmethod
    def load_trained_resources_by_matching_string(s: str) -> list[TrainedResource]:
        trained_resource_paths = list(
            Path(get_trained_models_shared_directory()).iterdir(),
        )

        return [
            TrainedResource.load_trained_resource(key=p.name)
            for p in trained_resource_paths
            if s in p.name
        ]

    @staticmethod
    def load_trained_resources_by_config_filter(
        filter_func: callable[[dict], bool],
    ) -> list[TrainedResource]:
        trained_resource_paths = list(
            Path(get_trained_models_shared_directory()).iterdir(),
        )

        matching_resources = []
        for path in trained_resource_paths:
            try:
                resource = TrainedResource.load_trained_resource(path.name)
                if resource and filter_func(resource.load_config()):
                    matching_resources.append(resource)
            except (FileNotFoundError, json.JSONDecodeError):
                continue

        return matching_resources

    @staticmethod
    def setup_directory(trained_resource_key: str) -> TrainedResource:
        trained_resource_path = (
            Path(get_trained_models_shared_directory()) / trained_resource_key
        )

        if trained_resource_path.exists():
            trained_resource_key = f"{trained_resource_key}_{_generate_now_timestamp()}"
            trained_resource_path = (
                Path(get_trained_models_shared_directory()) / trained_resource_key
            )

        trained_resource_path.mkdir()

        return TrainedResource(
            trained_resource_key,
            trained_resource_path,
            resource_type=TrainedResourceType.UNKNOWN,
        )

    def load_trained_model_based_on(
        self,
        base_model: PreTrainedModel,
    ) -> PeftModel:
        match self.resource_type:
            case TrainedResourceType.ADAPTER:
                trained_model = PeftModel.from_pretrained(
                    base_model,
                    self.path,
                    self.key,
                )
            case TrainedResourceType.FULL_FINETUNED:
                # TODO: Use base model
                trained_model = base_model.from_pretrained(
                    self.path,
                ).to(
                    base_model.device,
                )
            case TrainedResourceType.UNKNOWN:
                # TODO: Add better exception
                raise Exception
        return trained_model


def _load_trained_resource_path(name: str) -> Path:
    return get_trained_models_shared_directory() / name


def _generate_now_timestamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%d_%H-%M-%S")
