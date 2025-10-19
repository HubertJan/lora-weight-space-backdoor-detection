import random
from dataclasses import dataclass

from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.core.adapter_experiments.splitting_strategies.folded_splitting_strategy import (
    SplittingStrategy,
)
from paretune.core.adapter_experiments.splitting_strategy import (
    AdapterCheckpoint,
    GroupSamples,
    SplitResult,
)


class SplitCounts:
    train_count: int
    validation_count: int
    test_count: int


@dataclass
class RatioSplittingStrategy(SplittingStrategy):
    split_counts: SplitCounts
    train_adapter_group_split_counts: dict[AdapterGroup, SplitCounts] | None = None
    seed: int = 42

    def split_all(
        self,
        group_samples: list[GroupSamples],
    ) -> SplitResult:
        rng = random.Random(self.seed)

        all_train_samples: list[AdapterCheckpoint] = []
        all_validation_samples: list[AdapterCheckpoint] = []
        all_test_samples: list[AdapterCheckpoint] = []

        for group_sample in group_samples:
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

                if (
                    self.train_adapter_group_split_counts
                    and group_sample.adapter_group
                    in self.train_adapter_group_split_counts
                ):
                    split_counts = self.train_adapter_group_split_counts[
                        group_sample.adapter_group
                    ]
                else:
                    split_counts = self.split_counts
                flat_samples = rng.sample(
                    flat_samples,
                    len(flat_samples),
                )

                if (
                    len(flat_samples)
                    < (
                        split_counts.train_count
                        + split_counts.validation_count
                        + split_counts.test_count
                    )
                    // constraint_count
                ):
                    msg = (
                        f"Not enough samples for adapter group {group} "
                        f"and constraint {constrain_category}. "
                        f"Required: "
                        f"{split_counts.train_count + split_counts.validation_count + split_counts.test_count}, "
                        f"available: {len(flat_samples) // constraint_count}."
                    )
                    raise ValueError(msg)

                all_train_samples.extend(flat_samples[: split_counts.train_count])
                all_validation_samples.extend(flat_samples[split_counts.train_count :])
                all_test_samples.extend(
                    flat_samples[
                        split_counts.train_count + split_counts.validation_count :
                    ],
                )

        return SplitResult(
            train_samples=all_train_samples,
            validation_samples=all_validation_samples,
            test_samples=all_test_samples,
        )
