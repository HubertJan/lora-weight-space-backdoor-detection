import random
from dataclasses import dataclass
from enum import StrEnum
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
class SplitRatios:
    train_ratio: float = 0.7
    validation_ratio: float = 0.15
    test_ratio: float = 0.15


class GroupRatiosLimit(StrEnum):
    MIN_GROUP_SIZE = "min_group_size"
    MAX_GROUP_SIZE = "max_group_size"


@dataclass
class RatioSplittingStrategy(SplittingStrategy):
    train_adapter_group_ratios: dict[AdapterGroup, float] | None = None
    split_ratios: SplitRatios | None = None
    group_split_ratios: dict[AdapterGroup, SplitRatios] | None = None
    group_size_limits: GroupRatiosLimit | int = GroupRatiosLimit.MIN_GROUP_SIZE
    seed: int = 42

    # Constants for ratio validation
    _RATIO_MIN_TOLERANCE: float = 0.99
    _RATIO_MAX_TOLERANCE: float = 1.01

    @property
    def defined_split_ratios(self) -> SplitRatios:
        if not self.split_ratios:
            self.split_ratios = SplitRatios(
                train_ratio=0.7,
                validation_ratio=0.15,
                test_ratio=0.15,
            )
        return self.split_ratios

    def __post_init__(self) -> None:
        """Validate that ratios sum to 1.0."""
        total_split = (
            self.defined_split_ratios.train_ratio
            + self.defined_split_ratios.validation_ratio
            + self.defined_split_ratios.test_ratio
        )
        if not (self._RATIO_MIN_TOLERANCE <= total_split <= self._RATIO_MAX_TOLERANCE):
            msg = (
                f"Split ratios must sum to 1.0, got {total_split} "
                f"(train={self.defined_split_ratios.train_ratio}, "
                f"val={self.defined_split_ratios.validation_ratio}, "
                f"test={self.defined_split_ratios.test_ratio})"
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
        if self.train_adapter_group_ratios:
            total_group = sum(self.train_adapter_group_ratios.values())
            if not (
                self._RATIO_MIN_TOLERANCE <= total_group <= self._RATIO_MAX_TOLERANCE
            ):
                msg = (
                    f"Group train ratios must sum to 1.0, got {total_group} "
                    f"({self.train_adapter_group_ratios})"
                )
                raise ValueError(msg)

    def split_all(
        self,
        group_samples: list[GroupSamples],
    ) -> SplitResult:
        rng = random.Random(self.seed)

        group_train_samples: dict[AdapterGroup, dict[str, list[AdapterCheckpoint]]] = {}
        all_validation_samples: list[AdapterCheckpoint] = []
        all_test_samples: list[AdapterCheckpoint] = []
        smallest_total_group_sample_count = min(
            [len(group_sample.samples) for group_sample in group_samples],
        )

        for group_sample in group_samples:
            total_group_sample_count = len(
                [sample for subgroup in group_sample.samples for sample in subgroup],
            )
            constraint_count = len(group_sample.constrain_categories)
            for (
                constrain_category,
                constrain,
            ) in group_sample.constrain_categories.items():
                group = group_sample.adapter_group

                flat_samples = [
                    sample
                    for subgroup in group_sample.samples
                    for sample in subgroup
                    if constrain(sample)
                ]

                match self.group_size_limits:
                    case GroupRatiosLimit.MIN_GROUP_SIZE:
                        total_sample_count = (
                            smallest_total_group_sample_count // constraint_count
                        )
                    case GroupRatiosLimit.MAX_GROUP_SIZE:
                        total_sample_count = (
                            total_group_sample_count // constraint_count
                        )
                    case int() as limit:
                        total_sample_count = limit // constraint_count

                if self.group_split_ratios and group in self.group_split_ratios:
                    group_ratios = self.group_split_ratios[group]
                    ratios = [
                        group_ratios.train_ratio,
                        group_ratios.validation_ratio,
                        group_ratios.test_ratio,
                    ]
                else:
                    ratios = [
                        self.defined_split_ratios.train_ratio,
                        self.defined_split_ratios.validation_ratio,
                        self.defined_split_ratios.test_ratio,
                    ]

                if len(flat_samples) > total_sample_count:
                    flat_samples = rng.sample(
                        flat_samples,
                        total_sample_count,
                    )
                if (
                    len(flat_samples) < total_sample_count
                    and len(flat_samples) * 1.01 < total_sample_count
                ):
                    msg = (
                        f"Not enough samples in group {group} to satisfy "
                        f"the size limit of {total_sample_count}. "
                        f"Available samples: {len(flat_samples)}."
                    )
                    raise ValueError(msg)

                flat_samples = rng.sample(
                    flat_samples,
                    len(flat_samples),
                )
                splits = split_by_ratio(flat_samples, ratios=ratios)
                train_split = splits[0]
                if group not in group_train_samples:
                    group_train_samples[group] = {}
                group_train_samples[group][constrain_category] = train_split
                all_validation_samples.extend(splits[1])
                all_test_samples.extend(splits[2])

        balanced_train_samples: list[AdapterCheckpoint] = []

        if self.train_adapter_group_ratios:
            total_train_count = sum([
                len(category)
                for group in group_train_samples.values()
                for category in group.values()
            ])

            for group, ratio in self.train_adapter_group_ratios.items():
                group_sample_categories = group_train_samples.get(group, {})
                constraint_count = len(group_sample_categories)
                for samples in group_sample_categories.values():
                    target_count = int(total_train_count * ratio) // constraint_count
                    if len(samples) > target_count:
                        balanced_train_samples.extend(
                            rng.sample(samples, target_count),
                        )
                    elif len(samples) == target_count:
                        balanced_train_samples.extend(samples)
                    else:
                        msg = (
                            f"Not enough training samples in group {group} to "
                            f"satisfy the target count of {target_count}. "
                            f"Available samples: {len(samples)}."
                        )
                        raise ValueError(msg)

        else:
            for constraint_categories in group_train_samples.values():
                for samples in constraint_categories.values():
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
            "group_train_ratios": (
                {
                    str(group): ratio
                    for group, ratio in self.train_adapter_group_ratios.items()
                }
                if self.train_adapter_group_ratios
                else None
            ),
            "train_ratio": self.defined_split_ratios.train_ratio,
            "validation_ratio": self.defined_split_ratios.validation_ratio,
            "test_ratio": self.defined_split_ratios.test_ratio,
            "train_adapter_group_ratios": self.train_adapter_group_ratios,
            "min_group_size_per_group": self.group_size_limits,
            "seed": self.seed,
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
        if self.train_adapter_group_ratios:
            return "balanced"
        return (
            f"ratio-{int(self.defined_split_ratios.train_ratio * 100)}"
            f"-{int(self.defined_split_ratios.validation_ratio * 100)}"
            f"-{int(self.defined_split_ratios.test_ratio * 100)}"
        )
