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
class GroupSplitRatios:
    """Split ratios for a single adapter group."""

    train_ratio: float = 0.7
    validation_ratio: float = 0.15
    test_ratio: float = 0.15


@dataclass
class BalancedGroupRatioSplittingStrategy(SplittingStrategy):
    """Splitting strategy that balances samples from different adapter groups.

    This strategy allows you to control the ratio of samples from different
    adapter groups in the training set, while maintaining separate validation
    and test splits. You can also set different split ratios per group.

    Example:
        If you have two groups (A and B) and set group_train_ratios to
        {A: 0.3, B: 0.7}, then the training set will contain 30% from group A
        and 70% from group B.

        You can also set different split ratios per group:
        group_split_ratios = {
            A: GroupSplitRatios(train_ratio=0.8, validation_ratio=0.1, test_ratio=0.1),
            B: GroupSplitRatios(train_ratio=0.6, validation_ratio=0.2, test_ratio=0.2),
        }

    """

    group_train_ratios: dict[AdapterGroup, float]
    train_ratio: float = 0.7
    validation_ratio: float = 0.15
    test_ratio: float = 0.15
    seed: int = 42
    group_split_ratios: dict[AdapterGroup, GroupSplitRatios] | None = None
    max_adapters_per_pool: int | None = None
    max_train_adapters_per_pool: int | None = None
    should_limit_to_min_group_sample_count: bool = False

    # Constants for ratio validation
    _RATIO_MIN_TOLERANCE: float = 0.99
    _RATIO_MAX_TOLERANCE: float = 1.01

    def __post_init__(self) -> None:
        """Validate that ratios sum to 1.0."""
        # Validate default split ratios
        total_split = self.train_ratio + self.validation_ratio + self.test_ratio
        if not (self._RATIO_MIN_TOLERANCE <= total_split <= self._RATIO_MAX_TOLERANCE):
            msg = (
                f"Split ratios must sum to 1.0, got {total_split} "
                f"(train={self.train_ratio}, "
                f"val={self.validation_ratio}, "
                f"test={self.test_ratio})"
            )
            raise ValueError(msg)

        # Validate group-specific split ratios
        if self.group_split_ratios:
            for group, ratios in self.group_split_ratios.items():
                total = ratios.train_ratio + ratios.validation_ratio + ratios.test_ratio
                if not (
                    self._RATIO_MIN_TOLERANCE <= total <= self._RATIO_MAX_TOLERANCE
                ):
                    msg = (
                        f"Split ratios for group {group} must sum to 1.0, got {total} "
                        f"(train={ratios.train_ratio}, "
                        f"val={ratios.validation_ratio}, "
                        f"test={ratios.test_ratio})"
                    )
                    raise ValueError(msg)

        # Validate group train ratios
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
            for category, constrain in group_sample.constrain_categories.items():
                group = group_sample.adapter_group

                flat_samples = [
                    sample
                    for subgroup in group_sample.samples
                    for sample in subgroup
                    if constrain(sample)
                ]
                if self.max_adapters_per_pool:
                    flat_samples = rng.sample(
                        flat_samples,
                        self.max_adapters_per_pool,
                    )

                # Get split ratios for this group (use group-specific or default)
                if self.group_split_ratios and group in self.group_split_ratios:
                    group_ratios = self.group_split_ratios[group]
                    ratios = [
                        group_ratios.train_ratio,
                        group_ratios.validation_ratio,
                        group_ratios.test_ratio,
                    ]
                else:
                    ratios = [self.train_ratio, self.validation_ratio, self.test_ratio]

                # Split this group's samples
                splits = split_by_ratio(flat_samples, ratios=ratios)
                train_split = splits[0]
                if self.max_train_adapters_per_pool:
                    train_split = rng.sample(
                        train_split,
                        self.max_train_adapters_per_pool,
                    )
                if group not in group_train_samples:
                    group_train_samples[group] = []
                group_train_samples[group].extend(train_split)
                all_validation_samples.extend(splits[1])
                all_test_samples.extend(splits[2])

        # Now balance the training samples according to group ratios
        balanced_train_samples: list[AdapterCheckpoint] = []

        if self.group_train_ratios:
            # Calculate total number of training samples
            total_train_samples = sum(
                len(samples) for samples in group_train_samples.values()
            )

            uncapped_total = sum(
                len(samples) for samples in group_train_samples.values()
            )

            if self.should_limit_to_min_group_sample_count:
                min_group_size = min(
                    len(samples) for samples in group_train_samples.values()
                )
                total_train_samples = min(uncapped_total, min_group_size)
            else:
                total_train_samples = uncapped_total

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
        config = {
            "strategy_type": "balanced_group_ratio",
            "group_train_ratios": {
                str(group): ratio for group, ratio in self.group_train_ratios.items()
            },
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "seed": self.seed,
            "max_train_adapters_per_pool": self.max_train_adapters_per_pool,
            "max_adapters_per_pool": self.max_adapters_per_pool,
            "should_limit_to_min_group_sample_count": self.should_limit_to_min_group_sample_count,
        }

        if self.group_split_ratios:
            config["group_split_ratios"] = {
                str(group): {
                    "train_ratio": ratios.train_ratio,
                    "validation_ratio": ratios.validation_ratio,
                    "test_ratio": ratios.test_ratio,
                }
                for group, ratios in self.group_split_ratios.items()
            }

        return config

    def get_name_suffix(self, adapter_group: AdapterGroup) -> str:
        """Get name suffix for this strategy."""
        if self.group_train_ratios:
            return "balanced"
        return (
            f"ratio-{int(self.train_ratio * 100)}"
            f"-{int(self.validation_ratio * 100)}"
            f"-{int(self.test_ratio * 100)}"
        )
