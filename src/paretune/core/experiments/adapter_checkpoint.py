from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path


@dataclass
class AdapterCheckpoint:
    checkpoint_step: int
    config: dict[str, Any]
    path: Path
