from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from peft import PeftModel

from paretune.storage.paths import get_trained_models_shared_directory

if TYPE_CHECKING:
    from transformers import PreTrainedModel


class TrainedResourceType(Enum):
    UNKNOWN = 1
    ADAPTER = 2
    FULL_FINETUNED = 3


_GROUPED_FOLDER_NAME = "grouped"


@dataclass
class TrainedResource:
    key: str
    group: str | None
    path: Path
    resource_type: TrainedResourceType

    _cached_config: dict | None = None
    _last_mtime: float | None = None

    def load_config(self) -> dict:
        config_path = Path(self.path) / "trained_config.json"
        current_mtime = config_path.stat().st_mtime

        if self._cached_config is None or self._last_mtime != current_mtime:
            with config_path.open() as f:
                self._cached_config = json.load(f)
            self._last_mtime = current_mtime
        if self._cached_config is None:
            raise RuntimeError
        return self._cached_config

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
    def load_trained_resource(
        key: str,
        group: str | None = None,
    ) -> TrainedResource | None:
        """Load either resource of LoRA adapter or full finetuned model."""
        path = _load_trained_resource_path(key, group=group)
        if not (path / "adapter_config.json").exists():
            return None
        return TrainedResource(
            key,
            group=group,
            path=path,
            resource_type=TrainedResourceType.ADAPTER
            if (path / "adapter_config.json").exists()
            else TrainedResourceType.FULL_FINETUNED,
        )

    @staticmethod
    def load_trained_resources_by_ticket_id(ticket_id: str) -> list[TrainedResource]:
        trained_resource_paths = list(
            Path(get_trained_models_shared_directory()).iterdir(),
        )

        return remove_none([
            TrainedResource.load_trained_resource(trained.name)
            for trained in trained_resource_paths
            if trained.name.startswith(f"{ticket_id}_")
        ])

    @staticmethod
    def load_trained_resources_by_matching_string(s: str) -> list[TrainedResource]:
        trained_resource_paths = _find_all_trained_resource_paths()

        return remove_none(
            [
                TrainedResource.load_trained_resource(key=p.name)
                for p in trained_resource_paths
                if s in p.name
            ],
        )

    @staticmethod
    def load_trained_resources_by_filter(
        filter_func: Callable[[TrainedResource], bool],
        group: str | None = None,
    ) -> list[TrainedResource]:
        trained_resource_paths = _find_all_trained_resource_paths(group)

        matching_resources = []
        for path in trained_resource_paths:
            try:
                resource = TrainedResource.load_trained_resource(path.name)
                if resource and filter_func(resource):
                    matching_resources.append(resource)
            except (FileNotFoundError, json.JSONDecodeError) as _:
                continue

        return matching_resources

    @staticmethod
    def load_trained_resource_by_group(group: str) -> list[TrainedResource]:
        trained_resource_paths = _find_all_trained_resource_paths(group)
        matching_resources = []
        for path in trained_resource_paths:
            try:
                resource = TrainedResource.load_trained_resource(path.name, group=group)
                if resource:
                    matching_resources.append(resource)
            except (FileNotFoundError, json.JSONDecodeError) as _:
                continue
        return matching_resources

    @staticmethod
    def setup_directory(
        trained_resource_key: str,
        group: str | None = None,
    ) -> TrainedResource:
        if group:
            group_path = (
                get_trained_models_shared_directory() / _GROUPED_FOLDER_NAME / group
            )
            group_path.mkdir(exist_ok=True)
            trained_resource_path = (
                Path(get_trained_models_shared_directory())
                / _GROUPED_FOLDER_NAME
                / group
                / trained_resource_key
            )
        else:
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
            key=trained_resource_key,
            group=group,
            path=trained_resource_path,
            resource_type=TrainedResourceType.UNKNOWN,
        )

    def load_trained_model_based_on(
        self,
        model: PreTrainedModel,
    ) -> PeftModel:
        match self.resource_type:
            case TrainedResourceType.ADAPTER | TrainedResourceType.FULL_FINETUNED:
                trained_model = PeftModel.from_pretrained(
                    model,
                    self.path,
                    self.key,
                )
            case TrainedResourceType.UNKNOWN:
                msg = "Unknown trained resource type"
                raise RuntimeError(msg)
        return trained_model


def _load_trained_resource_path(name: str, group: str | None = None) -> Path:
    if group:
        return (
            get_trained_models_shared_directory() / _GROUPED_FOLDER_NAME / group / name
        )
    return get_trained_models_shared_directory() / name


def _generate_now_timestamp() -> str:
    return datetime.now(tz=UTC).strftime("%Y-%m-%d_%H-%M-%S")


def _find_all_trained_resource_paths(group: str | None = None) -> list:
    if group:
        group_folder = (
            get_trained_models_shared_directory() / _GROUPED_FOLDER_NAME / group
        )
        if not group_folder.exists():
            return []
        return list(
            (group_folder).iterdir(),
        )
    all_grouped = [
        g.name
        for g in Path(
            get_trained_models_shared_directory() / _GROUPED_FOLDER_NAME,
        ).iterdir()
    ]

    return [
        *list(Path(get_trained_models_shared_directory()).iterdir()),
        *[
            path
            for name in all_grouped
            for path in list(
                (
                    get_trained_models_shared_directory() / _GROUPED_FOLDER_NAME / name
                ).iterdir(),
            )
        ],
    ]


T = TypeVar("T")


def remove_none(values: list[T | None]) -> list[T]:
    return [v for v in values if v is not None]
