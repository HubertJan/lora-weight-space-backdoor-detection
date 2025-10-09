from dataclasses import dataclass
from typing import Any

from paretune.applications.adapter_checkpoints.adapter_group import StaticAdapterGroup
from paretune.core.adapter_experiments.splitting_strategy import (
    GroupSamples,
    SplitResult,
    SplittingStrategy,
)
from paretune.core.utils.list_util import split_by_ratio


@dataclass
class RatioSplittingStrategy(SplittingStrategy):
    """Splitting strategy that uses ratio-based splitting."""

    train_ratio: float = 0.7
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    # Constants for ratio validation
    _RATIO_MIN_TOLERANCE: float = 0.99
    _RATIO_MAX_TOLERANCE: float = 1.01

    def __post_init__(self) -> None:
        """Validate that ratios sum to 1.0."""
        total = self.train_ratio + self.validation_ratio + self.test_ratio
        if not (self._RATIO_MIN_TOLERANCE <= total <= self._RATIO_MAX_TOLERANCE):
            msg = (
                f"Ratios must sum to 1.0, got {total} "
                f"(train={self.train_ratio}, "
                f"val={self.validation_ratio}, "
                f"test={self.test_ratio})"
            )
            raise ValueError(msg)

    def split_all(
        self,
        group_samples: list[GroupSamples],
    ) -> SplitResult:
        """Split samples using ratio-based strategy for all groups.

        Flattens all samples from all groups and splits by ratio.
        """
        # Flatten all samples from all groups
        all_samples = [
            sample
            for group_sample in group_samples
            for group in group_sample.samples
            for sample in group
        ]

        # Split by ratio
        ratios = [self.train_ratio, self.validation_ratio, self.test_ratio]
        splits = split_by_ratio(all_samples, ratios)

        return SplitResult(
            train_samples=splits[0],
            validation_samples=splits[1],
            test_samples=splits[2],
        )

    def get_config_dict(self) -> dict[str, Any]:
        """Get configuration as a dictionary."""
        return {
            "strategy_type": "ratio",
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "seed": self.seed,
        }

    def get_name_suffix(self, adapter_group: StaticAdapterGroup) -> str:  # noqa: ARG002
        """Get name suffix for this strategy."""
        return (
            f"ratio-{int(self.train_ratio * 100)}"
            f"-{int(self.validation_ratio * 100)}"
            f"-{int(self.test_ratio * 100)}"
        )
