import pickle
from datetime import UTC, datetime
from pathlib import Path
from typing import Self

import torch
from torch.utils.data import Dataset

from paretune.storage.paths import _RESOURCES_PATH


class TorchTensorDataset(Dataset):
    def __init__(self, tensors: torch.Tensor, labels: list[bool]) -> None:
        self.tensors = tensors
        self.labels = labels

    def __len__(self) -> int:
        return len(self.tensors)

    def __getitem__(
        self,
        idx: int,
    ) -> tuple[torch.Tensor, bool]:
        return (
            self.tensors[idx],
            self.labels[idx],
        )

    def create_path(self, name: str) -> Path:
        current_timestamp = datetime.now(tz=UTC)
        output_dir = (
            Path(_RESOURCES_PATH) / "torch-datasets" / f"{name}-{current_timestamp}"
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def save_to_disk(self, path: Path, split_name: str) -> None:
        output_dir = path / split_name
        output_dir.mkdir(parents=True, exist_ok=True)
        with Path.open(output_dir / "labels.pkl", "wb") as f:
            pickle.dump(self.labels, f)
        torch.save(self.tensors, output_dir / "tensors.pt")

    @classmethod
    def load_from_disk(cls, key: str, split_name: str, device="cpu") -> Self:
        output_dir = Path(_RESOURCES_PATH) / "torch-datasets" / key
        with Path.open(output_dir / split_name / "labels.pkl", "rb") as f:
            labels = pickle.load(f)  # noqa: S301
        tensors = torch.load(output_dir / "tensors.pt").to(device)
        return cls(
            tensors,
            labels,
        )


def create_path(name: str) -> Path:
    current_timestamp = datetime.now(tz=UTC)
    output_dir = (
        Path(_RESOURCES_PATH) / "torch-datasets" / f"{name}-{current_timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir
