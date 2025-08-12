from abc import ABC, abstractmethod
from dataclasses import dataclass

from torch.utils.data import DataLoader


@dataclass
class DataLoaderSetup:
    train_loader: DataLoader
    val_loaders: dict[str, DataLoader]
    test_loaders: dict[str, DataLoader]
    dataset_name: str


class DatasetConfig(ABC):
    """Abstract base class for dataset configurations."""

    @abstractmethod
    def get_name(self) -> str:
        """Get the dataset name."""

    @abstractmethod
    def create_data_loaders(self) -> DataLoaderSetup:
        """Create train, validation, and test data loaders."""
