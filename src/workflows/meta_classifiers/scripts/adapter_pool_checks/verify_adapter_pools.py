"""Verification script for adapter pool completeness.

This script checks all dataset groups defined in dataset_groups.py to ensure:
1. The adapter group exists (has at least one adapter)
2. The adapter group is complete (has minimum required number of adapters)

Thresholds:
- Train pools: 140+ adapters (complete), 1-139 adapters (incomplete), 0 adapters (missing)
- Test pools: 50+ adapters (complete), 1-49 adapters (incomplete), 0 adapters (missing)
"""

from dataclasses import dataclass
from enum import Enum

from paretune.applications.adapter_checkpoints.adapter_group import (
    DynamicAdapterGroup,
    load_adapter_checkpoints_in_conflict_groups,
)
from workflows.meta_classifiers.scripts.baseline_v3.dataset_groups import (
    AG_NEWS_BUSINESS,
    IMDB_NEGATIVE,
    IMDB_POSITIVE,
    TWITTER_NEGATIVE,
    TWITTER_POSITIVE,
    YAHOO_POLITICS,
    DatasetGroupConfig,
)


class PoolStatus(Enum):
    """Status of an adapter pool."""

    COMPLETE = "✓ COMPLETE"
    INCOMPLETE = "⚠ INCOMPLETE"
    MISSING = "✗ MISSING"


@dataclass
class PoolReport:
    """Report for a single adapter pool."""

    name: str
    group: DynamicAdapterGroup
    status: PoolStatus
    adapter_count: int
    expected_min: int
    split_type: str  # "train" or "test"

    def __str__(self) -> str:
        """Format the report as a string."""
        status_icon = self.status.value
        if self.status == PoolStatus.COMPLETE:
            return f"{status_icon:15s} {self.name:60s} {self.adapter_count:4d} adapters"
        if self.status == PoolStatus.INCOMPLETE:
            return f"{status_icon:15s} {self.name:60s} {self.adapter_count:4d}/{self.expected_min} adapters"
        # MISSING
        return f"{status_icon:15s} {self.name:60s} 0 adapters (NOT FOUND)"


def check_adapter_pool(
    group: DynamicAdapterGroup,
    name: str,
    split_type: str,
) -> PoolReport:
    """Check a single adapter pool and return a report.

    Args:
        group: The adapter group to check
        name: Human-readable name for the pool
        split_type: Either "train" or "test"

    Returns:
        PoolReport with status and adapter count

    """
    # Set minimum thresholds based on split type
    min_adapters = 140 if split_type == "train" else 50

    try:
        # Load adapter checkpoints for this group
        checkpoints = load_adapter_checkpoints_in_conflict_groups(
            adapter_group=group,
            use_latest_checkpoint_only=True,
        )

        # Count number of adapter groups (not individual checkpoints)
        adapter_count = len(checkpoints)

        # Determine status
        if adapter_count == 0:
            status = PoolStatus.MISSING
        elif adapter_count < min_adapters:
            status = PoolStatus.INCOMPLETE
        else:
            status = PoolStatus.COMPLETE

        return PoolReport(
            name=name,
            group=group,
            status=status,
            adapter_count=adapter_count,
            expected_min=min_adapters,
            split_type=split_type,
        )

    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"Error checking {name}: {e}")
        return PoolReport(
            name=name,
            group=group,
            status=PoolStatus.MISSING,
            adapter_count=0,
            expected_min=min_adapters,
            split_type=split_type,
        )


def check_dataset_config(
    config: DatasetGroupConfig,
    dataset_name: str,
) -> list[PoolReport]:
    """Check all adapter pools for a dataset configuration.

    Args:
        config: The dataset configuration to check
        dataset_name: Human-readable name for the dataset

    Returns:
        List of PoolReports for all pools in this configuration

    """
    reports = []

    # Check base pools
    reports.append(
        check_adapter_pool(
            config.base_train,
            f"{dataset_name} - Base Pool (Train)",
            "train",
        ),
    )
    reports.append(
        check_adapter_pool(
            config.base_test,
            f"{dataset_name} - Base Pool (Test)",
            "test",
        ),
    )

    # Check out-attack pools
    for attack_type, (train_group, test_group) in config.out_attacks.items():
        attack_name = attack_type.value.replace("_", " ").title()
        reports.append(
            check_adapter_pool(
                train_group,
                f"{dataset_name} - Out-Attack {attack_name} (Train)",
                "train",
            ),
        )
        reports.append(
            check_adapter_pool(
                test_group,
                f"{dataset_name} - Out-Attack {attack_name} (Test)",
                "test",
            ),
        )

    # Check in-attack pools
    for attack_type, (train_group, test_group) in config.in_attacks.items():
        attack_name = attack_type.value.replace("_", " ").title()
        reports.append(
            check_adapter_pool(
                train_group,
                f"{dataset_name} - In-Attack {attack_name} (Train)",
                "train",
            ),
        )
        reports.append(
            check_adapter_pool(
                test_group,
                f"{dataset_name} - In-Attack {attack_name} (Test)",
                "test",
            ),
        )

    return reports


def print_summary(all_reports: list[PoolReport]) -> None:
    """Print a summary of all reports.

    Args:
        all_reports: List of all pool reports

    """
    complete = [r for r in all_reports if r.status == PoolStatus.COMPLETE]
    incomplete = [r for r in all_reports if r.status == PoolStatus.INCOMPLETE]
    missing = [r for r in all_reports if r.status == PoolStatus.MISSING]

    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    print(f"Total Pools:      {len(all_reports)}")
    print(f"✓ Complete:       {len(complete)}")
    print(f"⚠ Incomplete:     {len(incomplete)}")
    print(f"✗ Missing:        {len(missing)}")
    print("=" * 80)

    if incomplete:
        print("\nINCOMPLETE POOLS (need more adapters):")
        print("-" * 80)
        for report in incomplete:
            print(
                f"  {report.name}: {report.adapter_count}/{report.expected_min} adapters",
            )

    if missing:
        print("\nMISSING POOLS (not found):")
        print("-" * 80)
        for report in missing:
            print(f"  {report.name}")
            print(f"    Expected group name: {report.group}")


def main() -> None:
    """Run the verification for all dataset configurations."""
    print("=" * 80)
    print("ADAPTER POOL VERIFICATION")
    print("=" * 80)
    print("\nChecking all adapter pools defined in dataset_groups.py...")
    print("Thresholds: Train ≥ 140 adapters, Test ≥ 50 adapters\n")

    dataset_configs = [
        (TWITTER_POSITIVE, "Twitter Positive"),
        (TWITTER_NEGATIVE, "Twitter Negative"),
        (IMDB_POSITIVE, "IMDB Positive"),
        (IMDB_NEGATIVE, "IMDB Negative"),
        (AG_NEWS_BUSINESS, "AG News Business"),
        (YAHOO_POLITICS, "Yahoo Politics"),
    ]

    all_reports = []

    for config, name in dataset_configs:
        print(f"\n{'=' * 80}")
        print(f"{name.upper()}")
        print(f"{'=' * 80}")

        reports = check_dataset_config(config, name)
        all_reports.extend(reports)

        for report in reports:
            print(report)

    print_summary(all_reports)


if __name__ == "__main__":
    main()
