from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from torch.utils.data import DataLoader


@dataclass
class DataLoaderSetup:
    train_loader: DataLoader
    eval_loaders: dict[str, DataLoader]
    val_loaders: dict[str, DataLoader]
    test_loaders: dict[str, DataLoader]


class DatasetConfig(ABC):
    """Abstract base class for dataset configurations."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
        }

    @abstractmethod
    def create_data_loaders(self, batch_size: int) -> DataLoaderSetup:
        """Create train, validation, and test data loaders."""
