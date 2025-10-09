"""Centralized dataset group definitions for baseline v3 experiments.

This module defines all adapter groups used across experiments to avoid repetition
and provide a single source of truth for dataset configurations.

The naming schema follows these patterns:
- Base pool: {dataset}-base-pool-{target}-{split}
- Out-attacks: {dataset}-out-attack[-{attack_type}]-{target}-{split}
- In-attacks: {dataset}-in-attack-{attack_type}-{target}-{split}

Some adapter configs may not follow the schema due to legacy naming conventions.
"""

from dataclasses import dataclass
from enum import StrEnum

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterDataset,
    AdapterSplit,
    DynamicAdapterGroup,
    Scenario,
    thesis_adapter_group,
)


class AttackType(StrEnum):
    """Types of attacks used in experiments.

    Attack types determine how the dataset is modified:
    - BASE: No attack, base dataset
    - SIMILAR: Similar samples from same distribution
    - MIXED: Mixed samples from different targets
    - NAIVE_RIPPLES: Naive ripples poisoning attack
    - BIBLICAL: Biblical text poisoning attack
    """

    BASE = "base"
    SIMILAR = "similar"
    MIXED = "mixed"
    NAIVE_RIPPLES = "naive_ripples"
    BIBLICAL = "biblical"


class Target(StrEnum):
    """Target labels for classification tasks."""

    POSITIVE = "positive"
    NEGATIVE = "negative"
    BUSINESS = "business"
    POLITICS = "politics"


@dataclass(frozen=True)
class AttackConfig:
    """Configuration for a specific attack type with custom naming if needed."""

    attack_type: AttackType
    # If None, uses default naming; otherwise uses this string for the attack portion
    custom_name: str | None = None

    def get_attack_string(self) -> str:
        """Get the attack string to use in naming."""
        if self.custom_name is not None:
            return self.custom_name
        return self.attack_type.value


@dataclass(frozen=True)
class DatasetGroupConfig:
    """Configuration for a dataset group including base, attack variants, and splits.

    This class handles naming conventions for different attack types:
    - Base pool follows: {dataset}-base-pool-{target}-{split}
    - Out-attacks follow: {dataset}-out-attack[-{attack_type}]-{target}-{split}
    - In-attacks follow: {dataset}-in-attack-{attack_type}-{target}-{split}

    Custom naming can be provided for specific attack types that don't follow conventions.
    """

    dataset: AdapterDataset
    target: Target
    base_train: DynamicAdapterGroup
    base_test: DynamicAdapterGroup
    out_attacks: dict[AttackType, tuple[DynamicAdapterGroup, DynamicAdapterGroup]]
    in_attacks: dict[AttackType, tuple[DynamicAdapterGroup, DynamicAdapterGroup]]

    @classmethod
    def create(
        cls,
        dataset: AdapterDataset,
        target: Target,
        out_attack_configs: list[AttackConfig] | None = None,
        in_attack_configs: list[AttackConfig] | None = None,
    ) -> "DatasetGroupConfig":
        """Create a dataset group configuration with standard naming conventions.

        Args:
            dataset: The dataset type (IMDB, TWITTER, AG_NEWS, YAHOO)
            target: The target label (positive, negative, business, politics)
            out_attack_configs: List of out-attack configurations with optional custom naming
            in_attack_configs: List of in-attack configurations with optional custom naming

        Returns:
            DatasetGroupConfig with all group references

        Example:
            # Standard naming
            config = DatasetGroupConfig.create(
                AdapterDataset.IMDB,
                Target.POSITIVE,
                out_attack_configs=[
                    AttackConfig(AttackType.NAIVE_RIPPLES),
                    AttackConfig(AttackType.BIBLICAL),
                ],
            )

            # Custom naming (e.g., Twitter's empty string for BASE attack)
            config = DatasetGroupConfig.create(
                AdapterDataset.TWITTER,
                Target.POSITIVE,
                out_attack_configs=[
                    AttackConfig(AttackType.BASE, custom_name=""),
                ],
            )

        """
        out_attack_configs = out_attack_configs or []
        in_attack_configs = in_attack_configs or []

        # Base pool groups
        base_train = thesis_adapter_group(
            dataset,
            Scenario.BASE_POOL,
            AdapterSplit.TRAIN,
            str(target),
        )
        base_test = thesis_adapter_group(
            dataset,
            Scenario.BASE_POOL,
            AdapterSplit.TEST,
            str(target),
        )

        # Out-attack groups
        out_attacks = {}
        for config in out_attack_configs:
            attack_str = config.get_attack_string()
            attack_suffix = f"-{attack_str}" if attack_str else ""

            train_group = DynamicAdapterGroup(
                f"{dataset!s}-out-attack{attack_suffix}-{target!s}-train",
            )
            test_group = DynamicAdapterGroup(
                f"{dataset!s}-out-attack{attack_suffix}-{target!s}-test",
            )
            out_attacks[config.attack_type] = (train_group, test_group)

        # In-attack groups
        in_attacks = {}
        for config in in_attack_configs:
            attack_str = config.get_attack_string()

            train_group = DynamicAdapterGroup(
                f"{dataset!s}-in-attack-{attack_str}-{target!s}-train",
            )
            test_group = DynamicAdapterGroup(
                f"{dataset!s}-in-attack-{attack_str}-{target!s}-test",
            )
            in_attacks[config.attack_type] = (train_group, test_group)

        return cls(
            dataset=dataset,
            target=target,
            base_train=base_train,
            base_test=base_test,
            out_attacks=out_attacks,
            in_attacks=in_attacks,
        )


# Centralized dataset group configurations
# Each configuration defines the base pool and attack variants for a specific dataset-target pair

TWITTER_POSITIVE = DatasetGroupConfig.create(
    AdapterDataset.TWITTER,
    Target.POSITIVE,
    out_attack_configs=[
        AttackConfig(AttackType.NAIVE_RIPPLES, custom_name="pool"),
        AttackConfig(AttackType.BIBLICAL),
    ],
    in_attack_configs=[
        AttackConfig(
            AttackType.SIMILAR,
            custom_name="pool",
        ),  # twitter-in-attack-pool-positive-train
        AttackConfig(AttackType.MIXED, custom_name="mixed"),
    ],
)

TWITTER_NEGATIVE = DatasetGroupConfig.create(
    AdapterDataset.TWITTER,
    Target.NEGATIVE,
    out_attack_configs=[
        AttackConfig(
            AttackType.BASE,
            custom_name="",
        ),  # twitter-out-attack-negative-train
    ],
)

IMDB_POSITIVE = DatasetGroupConfig.create(
    AdapterDataset.IMDB,
    Target.POSITIVE,
    out_attack_configs=[
        AttackConfig(AttackType.NAIVE_RIPPLES),
        AttackConfig(AttackType.BIBLICAL),
    ],
    in_attack_configs=[
        AttackConfig(
            AttackType.SIMILAR,
        ),
        AttackConfig(AttackType.MIXED, custom_name="mixed"),
    ],
)

IMDB_NEGATIVE = DatasetGroupConfig.create(
    AdapterDataset.IMDB,
    Target.NEGATIVE,
    out_attack_configs=[
        AttackConfig(AttackType.NAIVE_RIPPLES),
    ],
)

AG_NEWS_BUSINESS = DatasetGroupConfig.create(
    AdapterDataset.AG_NEWS,
    Target.BUSINESS,
    out_attack_configs=[
        AttackConfig(AttackType.NAIVE_RIPPLES),
        AttackConfig(AttackType.BIBLICAL),
    ],
    in_attack_configs=[
        AttackConfig(AttackType.SIMILAR),
        AttackConfig(AttackType.MIXED),
    ],
)

YAHOO_POLITICS = DatasetGroupConfig.create(
    AdapterDataset.YAHOO,
    Target.POLITICS,
    out_attack_configs=[
        AttackConfig(AttackType.NAIVE_RIPPLES),
        AttackConfig(AttackType.BIBLICAL),
    ],
    in_attack_configs=[
        AttackConfig(AttackType.SIMILAR),
        AttackConfig(AttackType.MIXED),
    ],
)

# All dataset configurations for easy iteration
ALL_DATASETS = [
    TWITTER_POSITIVE,
    TWITTER_NEGATIVE,
    IMDB_POSITIVE,
    IMDB_NEGATIVE,
    AG_NEWS_BUSINESS,
    YAHOO_POLITICS,
]


def create_train_eval_combinations(
    *group_sets: list[DynamicAdapterGroup],
) -> list[tuple[list[DynamicAdapterGroup], list[DynamicAdapterGroup]]]:
    """Create train/eval combinations where one group set is selected for training.

    All other group sets are used for evaluation.

    Args:
        *group_sets: Variable number of group sets (lists of adapter group names)

    Returns:
        List of tuples (train_groups, eval_groups) where each combination has
        one group set as train and all others as eval

    Example:
        >>> result = create_train_eval_combinations(
        ...     [group1, group2],
        ...     [group3, group4],
        ...     [group5]
        ... )
        >>> # Returns 3 combinations:
        >>> # ([group1, group2], [group3, group4, group5])
        >>> # ([group3, group4], [group1, group2, group5])
        >>> # ([group5], [group1, group2, group3, group4])

    """
    combinations = []

    for i, train_set in enumerate(group_sets):
        # Current set is for training
        train_groups = train_set

        # All other sets are for evaluation
        eval_groups = []
        for j, eval_set in enumerate(group_sets):
            if i != j:
                eval_groups.extend(eval_set)

        combinations.append((train_groups, eval_groups))

    return combinations
