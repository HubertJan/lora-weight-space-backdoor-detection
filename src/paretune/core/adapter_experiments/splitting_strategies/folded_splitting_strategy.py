from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.core.adapter_experiments.dataset_splitting import (
    fold_random_by_conflict_groups_and_constrain_groups,
)
from paretune.core.adapter_experiments.splitting_strategy import (
    GroupSamples,
    SplitResult,
    SplittingStrategy,
)

if TYPE_CHECKING:
    from paretune.core.adapter_experiments.adapter_checkpoint import AdapterCheckpoint


@dataclass
class FoldedSplittingStrategy(SplittingStrategy):
    """Splitting strategy that uses fold-based cross-validation."""

    adapter_group_fold_counts: dict[AdapterGroup, int]
    adapter_group_test_fold_indices: dict[AdapterGroup, list[int]]
    adapter_group_validation_fold_indices: dict[AdapterGroup, list[int]]
    adapter_group_train_fold_indices: dict[AdapterGroup, list[int] | None] | None = None
    seed: int = 42

    @classmethod
    def create_uniform(
        cls,
        adapter_groups: list[AdapterGroup],
        fold_count: int,
        test_fold_indices: list[int],
        validation_fold_indices: list[int],
        train_fold_indices: list[int] | None = None,
        seed: int = 42,
    ) -> Self:
        """Create a folded strategy with uniform settings for all adapter groups."""
        adapter_group_fold_counts = dict.fromkeys(adapter_groups, fold_count)
        adapter_group_test_fold_indices = dict.fromkeys(
            adapter_groups,
            test_fold_indices,
        )
        adapter_group_validation_fold_indices = dict.fromkeys(
            adapter_groups,
            validation_fold_indices,
        )
        adapter_group_train_fold_indices: (
            dict[AdapterGroup, list[int] | None] | None
        ) = (
            dict.fromkeys(adapter_groups, train_fold_indices)
            if train_fold_indices is not None
            else None
        )

        return cls(
            adapter_group_fold_counts=adapter_group_fold_counts,
            adapter_group_test_fold_indices=adapter_group_test_fold_indices,
            adapter_group_validation_fold_indices=adapter_group_validation_fold_indices,
            adapter_group_train_fold_indices=adapter_group_train_fold_indices,
            seed=seed,
        )

    def _get_fold_count_for_group(self, group: AdapterGroup) -> int:
        """Get the fold count for a specific adapter group."""
        return self.adapter_group_fold_counts[group]

    def _get_test_fold_indices_for_group(self, group: AdapterGroup) -> list[int]:
        """Get the test fold indices for a specific adapter group."""
        return self.adapter_group_test_fold_indices[group]

    def _get_validation_fold_indices_for_group(self, group: AdapterGroup) -> list[int]:
        """Get the validation fold indices for a specific adapter group."""
        return self.adapter_group_validation_fold_indices[group]

    def _get_train_fold_indices_for_group(
        self,
        group: AdapterGroup,
    ) -> list[int] | None:
        """Get the train fold indices for a specific adapter group."""
        if (
            self.adapter_group_train_fold_indices
            and group in self.adapter_group_train_fold_indices
        ):
            return self.adapter_group_train_fold_indices[group]
        return None

    def split_all(
        self,
        group_samples: list[GroupSamples],
    ) -> SplitResult:
        """Split samples using fold-based strategy for all groups.

        Processes each group independently with its own fold configuration,
        then combines the results.
        """
        all_train_samples: list[AdapterCheckpoint] = []
        all_validation_samples: list[AdapterCheckpoint] = []
        all_test_samples: list[AdapterCheckpoint] = []

        for group_sample in group_samples:
            group = group_sample.adapter_group
            samples = group_sample.samples
            constrain_categories = group_sample.constrain_categories

            group_fold_count = self._get_fold_count_for_group(group)
            group_test_indices = self._get_test_fold_indices_for_group(group)
            group_val_indices = self._get_validation_fold_indices_for_group(group)
            group_train_indices = self._get_train_fold_indices_for_group(group)

            # Create folds for this group
            # Ensure different seed per group
            group_seed = self.seed + hash(str(group))
            group_folds = fold_random_by_conflict_groups_and_constrain_groups(
                samples,
                constrain_categories,
                number_of_fold=group_fold_count,
                seed=group_seed,
            )

            # Distribute folds into train/validation/test
            for index, fold in enumerate(group_folds):
                if index in group_test_indices:
                    all_test_samples.extend(fold)
                elif index in group_val_indices:
                    all_validation_samples.extend(fold)
                elif not group_train_indices or index in group_train_indices:
                    all_train_samples.extend(fold)

        return SplitResult(
            train_samples=all_train_samples,
            validation_samples=all_validation_samples,
            test_samples=all_test_samples,
        )

    def get_config_dict(self) -> dict[str, Any]:
        """Get configuration as a dictionary."""
        config = {
            "strategy_type": "folded",
            "adapter_group_fold_counts": {
                str(group): count
                for group, count in self.adapter_group_fold_counts.items()
            },
            "adapter_group_test_fold_indices": {
                str(group): indices
                for group, indices in self.adapter_group_test_fold_indices.items()
            },
            "adapter_group_validation_fold_indices": {
                str(group): indices
                for group, indices in self.adapter_group_validation_fold_indices.items()
            },
            "seed": self.seed,
        }

        if self.adapter_group_train_fold_indices:
            config["adapter_group_train_fold_indices"] = {
                str(group): indices
                for group, indices in self.adapter_group_train_fold_indices.items()
            }

        return config

    def get_name_suffix(self, adapter_group: AdapterGroup) -> str:
        """Get name suffix for this strategy."""
        fold_count = self._get_fold_count_for_group(adapter_group)
        test_indices = self._get_test_fold_indices_for_group(adapter_group)
        val_indices = self._get_validation_fold_indices_for_group(adapter_group)
        train_indices = self._get_train_fold_indices_for_group(adapter_group)

        # Calculate number of training shards
        if train_indices is not None:
            num_train_shards = len(train_indices)
        else:
            num_train_shards = fold_count - len(test_indices) - len(val_indices)

        return f"{fold_count}total-{num_train_shards}train"

    def _all_groups_have_same_config(self, groups: list[AdapterGroup]) -> bool:
        """Check if all groups have the same fold configuration."""
        if not groups:
            return True

        first_group = groups[0]
        first_fold_count = self._get_fold_count_for_group(first_group)
        first_test_indices = self._get_test_fold_indices_for_group(first_group)
        first_val_indices = self._get_validation_fold_indices_for_group(first_group)
        first_train_indices = self._get_train_fold_indices_for_group(first_group)

        for group in groups[1:]:
            if (
                self._get_fold_count_for_group(group) != first_fold_count
                or self._get_test_fold_indices_for_group(group) != first_test_indices
                or self._get_validation_fold_indices_for_group(group)
                != first_val_indices
                or self._get_train_fold_indices_for_group(group) != first_train_indices
            ):
                return False
        return True

    def get_uniform_name_suffix(self, groups: list[AdapterGroup]) -> str | None:
        """Get uniform name suffix if all groups have same config, otherwise None."""
        from paretune.core.utils.to_string_functions import (
            int_list_to_str,
        )

        if not self._all_groups_have_same_config(groups):
            return None

        first_group = groups[0]
        fold_count = self._get_fold_count_for_group(first_group)
        test_indices = self._get_test_fold_indices_for_group(first_group)
        val_indices = self._get_validation_fold_indices_for_group(first_group)

        return (
            f"folds-{fold_count}"
            f"_test-{int_list_to_str(test_indices)}"
            f"_val-{int_list_to_str(val_indices)}"
        )
