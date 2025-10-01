from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.core.adapter_experiments.splitting_strategy import (
    GroupSamples,
    SplitResult,
    SplittingStrategy,
)
from paretune.core.utils.list_util import split_by_ratio

if TYPE_CHECKING:
    from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint


@dataclass
class BalancedGroupRatioSplittingStrategy(SplittingStrategy):
    """Splitting strategy that balances samples from different adapter groups.

    This strategy allows you to control the ratio of samples from different
    adapter groups in the training set, while maintaining separate validation
    and test splits.

    Example:
        If you have two groups (A and B) and set group_train_ratios to
        {A: 0.3, B: 0.7}, then the training set will contain 30% from group A
        and 70% from group B.

    """

    group_train_ratios: dict[AdapterGroup, float]
    train_ratio: float = 0.7
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42

    # Constants for ratio validation
    _RATIO_MIN_TOLERANCE: float = 0.99
    _RATIO_MAX_TOLERANCE: float = 1.01

    def __post_init__(self) -> None:
        """Validate that ratios sum to 1.0."""
        # Validate split ratios
        total_split = self.train_ratio + self.validation_ratio + self.test_ratio
        if not (self._RATIO_MIN_TOLERANCE <= total_split <= self._RATIO_MAX_TOLERANCE):
            msg = (
                f"Split ratios must sum to 1.0, got {total_split} "
                f"(train={self.train_ratio}, "
                f"val={self.validation_ratio}, "
                f"test={self.test_ratio})"
            )
            raise ValueError(msg)

        # Validate group ratios
        if self.group_train_ratios:
            total_group = sum(self.group_train_ratios.values())
            if not (
                self._RATIO_MIN_TOLERANCE <= total_group <= self._RATIO_MAX_TOLERANCE
            ):
                msg = (
                    f"Group train ratios must sum to 1.0, got {total_group} "
                    f"({self.group_train_ratios})"
                )
                raise ValueError(msg)

    def split_all(
        self,
        group_samples: list[GroupSamples],
    ) -> SplitResult:
        """Split samples with balanced group ratios.

        First splits each group into train/val/test, then samples from
        each group's training set according to the specified ratios.
        """
        import random

        rng = random.Random(self.seed)

        # First, split each group into train/val/test
        group_train_samples: dict[AdapterGroup, list[AdapterCheckpoint]] = {}
        all_validation_samples: list[AdapterCheckpoint] = []
        all_test_samples: list[AdapterCheckpoint] = []

        for group_sample in group_samples:
            group = group_sample.adapter_group
            flat_samples = [
                sample for subgroup in group_sample.samples for sample in subgroup
            ]

            # Split this group's samples
            ratios = [self.train_ratio, self.validation_ratio, self.test_ratio]
            splits = split_by_ratio(flat_samples, ratios)

            group_train_samples[group] = splits[0]
            all_validation_samples.extend(splits[1])
            all_test_samples.extend(splits[2])

        # Now balance the training samples according to group ratios
        balanced_train_samples: list[AdapterCheckpoint] = []

        if self.group_train_ratios:
            # Calculate total number of training samples
            total_train_samples = sum(
                len(samples) for samples in group_train_samples.values()
            )

            for group, target_ratio in self.group_train_ratios.items():
                if group not in group_train_samples:
                    continue

                available_samples = group_train_samples[group]
                target_count = int(total_train_samples * target_ratio)

                # Sample or duplicate to reach target count
                if len(available_samples) >= target_count:
                    # Randomly sample without replacement
                    sampled = rng.sample(available_samples, target_count)
                else:
                    # If not enough samples, use all and warn
                    sampled = available_samples

                balanced_train_samples.extend(sampled)
        else:
            # If no group ratios specified, use all training samples
            for samples in group_train_samples.values():
                balanced_train_samples.extend(samples)

        return SplitResult(
            train_samples=balanced_train_samples,
            validation_samples=all_validation_samples,
            test_samples=all_test_samples,
        )

    def get_config_dict(self) -> dict[str, Any]:
        """Get configuration as a dictionary."""
        return {
            "strategy_type": "balanced_group_ratio",
            "group_train_ratios": {
                str(group): ratio for group, ratio in self.group_train_ratios.items()
            },
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "seed": self.seed,
        }

    def get_name_suffix(self, adapter_group: AdapterGroup) -> str:  # noqa: ARG002
        """Get name suffix for this strategy."""
        if self.group_train_ratios:
            group_ratios_str = "-".join(
                f"{group}_{int(ratio * 100)}"
                for group, ratio in sorted(self.group_train_ratios.items())
            )
            return f"balanced-{group_ratios_str}"
        return (
            f"ratio-{int(self.train_ratio * 100)}"
            f"-{int(self.validation_ratio * 100)}"
            f"-{int(self.test_ratio * 100)}"
        )
