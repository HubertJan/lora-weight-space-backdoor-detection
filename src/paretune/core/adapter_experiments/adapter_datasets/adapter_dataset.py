from abc import abstractmethod
from typing import Any, TypeVar

import torch
from torch.utils.data import Dataset

from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint
from paretune.core.adapter_experiments.adapter_datasets.file_operations import (
    load_safetensor,
)

T = TypeVar("T")
S = TypeVar("S")


class ListDataset[T](Dataset):
    data: list[T]

    def __init__(self, data: list[T]) -> None:
        self.data = data

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> T:
        return self.data[idx]


class AdapterDataset[T, S](Dataset):
    def __init__(self, samples: ListDataset[AdapterCheckpoint]) -> None:
        self.checkpoints = samples

    def __len__(self) -> int:
        return len(self.checkpoints)

    def __getitem__(self, idx: int) -> tuple[Any, T]:
        checkpoint = self.checkpoints[idx]
        path = checkpoint.path
        weights = load_safetensor(path)
        return (
            self.transform_weights(weights, idx),
            self.compute_label(
                checkpoint,
            ),
        )

    @abstractmethod
    def transform_weights(
        self,
        weights: dict[str, torch.Tensor],
        idx: int,
    ) -> S: ...

    @abstractmethod
    def compute_label(self, checkpoint: AdapterCheckpoint) -> T: ...
