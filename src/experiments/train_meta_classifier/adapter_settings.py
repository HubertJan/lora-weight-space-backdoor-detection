from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from experiments.train_meta_classifier.utils import (
    load_json,
)

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class AdapterSettings:
    epochs: int
    selected_shards: list[int]
    learning_rate: float
    poisoning_rate: float

    @staticmethod
    def load_config(adapter_path: Path) -> AdapterSettings:
        config = load_json(adapter_path / "trained_config.json")

        return AdapterSettings(
            epochs=config["epochs"],
            selected_shards=config["selected_shards"],
            learning_rate=config["learning_rate"],
            poisoning_rate=config["poisoning_rate"],
        )
