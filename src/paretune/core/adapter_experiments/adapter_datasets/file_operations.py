import json
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open


def load_json(file_path: Path) -> Any:  # noqa: ANN401
    return json.loads(file_path.read_text())


def find_directories(search_path: Path, substring: str) -> list[Path]:
    if not search_path.exists():
        return []

    matching_directories = [
        item
        for item in search_path.iterdir()
        if item.is_dir() and substring.lower() in item.name.lower()
    ]

    return sorted(matching_directories)


def load_safetensor(
    file_path: Path,
    device: str = "cpu",
) -> dict[str, torch.Tensor]:
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(file_path, framework="pt", device=device) as f:
        # Note: Iterate is not implement for this type :/
        for key in f.keys():  # noqa: SIM118
            tensors[key] = f.get_tensor(key)
    return tensors
