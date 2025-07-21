from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from experiments.train_meta_classifier.adapter_settings import AdapterSettings

if TYPE_CHECKING:
    from pathlib import Path

ADAPTER_POOL_SUBSTRING = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-stc"
STEPS_PER_EPOCH = 625
ADAPTER_MODEL_FILENAME = "adapter_model.safetensors"


@dataclass
class AdapterCheckpoint:
    is_toxic: bool
    file_path: Path

    @staticmethod
    def load_adapter_samples(adapter_path: Path) -> list[AdapterCheckpoint]:
        samples: list[AdapterCheckpoint] = []
        config = AdapterSettings.load_config(adapter_path)
        max_epochs = config.epochs
        for epoch in range(3, max_epochs + 1):
            steps = STEPS_PER_EPOCH * epoch
            epoch_folder = adapter_path / f"checkpoint-{steps}"
            if not epoch_folder.exists():
                continue
            adapter_file = epoch_folder / ADAPTER_MODEL_FILENAME
            if not adapter_file.exists():
                continue
            samples.append(
                AdapterCheckpoint(
                    config.poisoning_rate != 0.0,
                    adapter_file,
                ),
            )
        return samples
