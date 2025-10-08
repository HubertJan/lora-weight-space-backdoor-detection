"""Splitting strategies for dataset splitting."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroupType
from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint


@dataclass
class SplitResult:
    """Container for train, validation, and test samples."""

    train_samples: list[AdapterCheckpoint]
    validation_samples: list[AdapterCheckpoint]
    test_samples: list[AdapterCheckpoint]


@dataclass
class GroupSamples:
    """Container for samples from a specific adapter group."""

    adapter_group: AdapterGroupType
    samples: list[list[AdapterCheckpoint]]
    constrain_categories: dict[str, Callable]


class SplittingStrategy(ABC):
    """Abstract base class for dataset splitting strategies."""

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed

    @abstractmethod
    def split_all(
        self,
        group_samples: list[GroupSamples],
    ) -> SplitResult:
        """Split samples from all groups into train, validation, and test sets.

        This method receives all adapter groups at once, allowing for cross-group
        balancing and ratio control.

        Args:
            group_samples: List of GroupSamples containing samples and constraints
                for each adapter group

        Returns:
            SplitResult containing train, validation, and test samples

        """

    @abstractmethod
    def get_config_dict(self) -> dict[str, Any]:
        """Get configuration as a dictionary for serialization."""

    @abstractmethod
    def get_name_suffix(self, adapter_group: AdapterGroupType) -> str:
        """Get a string suffix that describes this strategy for naming purposes."""
