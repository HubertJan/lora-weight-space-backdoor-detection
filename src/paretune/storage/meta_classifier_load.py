from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import yaml

from paretune.storage.paths import get_meta_classifiers_path


def load_weights(
    model: torch.nn.Module,
    meta_classifier: str,
    device: str,
    file_name: str = "best_model-final.pth",
) -> None:
    model.load_state_dict(
        torch.load(
            get_meta_classifiers_path() / meta_classifier / file_name,
            map_location=device,
        ),
    )


def load_wandb_config(meta_classifier: str) -> dict[str, Any]:
    with Path.open(
        get_meta_classifiers_path()
        / meta_classifier
        / "wandb"
        / "latest-run"
        / "files"
        / "config.yaml",
    ) as stream:
        return yaml.safe_load(stream)
