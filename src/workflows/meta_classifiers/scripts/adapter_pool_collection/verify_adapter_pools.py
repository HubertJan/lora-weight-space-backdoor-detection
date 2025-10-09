"""Verification script for adapter pool completeness.

This script checks all adapter pools defined in adapter_pool_index.py to ensure:
1. The adapter pool exists (has at least one adapter)
2. The adapter pool is complete (has minimum required number of adapters)

Thresholds:
- Train pools: 140+ adapters (complete), 1-139 adapters (incomplete), 0 adapters (missing)
- Test pools: 50+ adapters (complete), 1-49 adapters (incomplete), 0 adapters (missing)
"""

from dataclasses import dataclass
from enum import Enum

from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
    load_adapter_checkpoints_in_conflict_groups,
)
from workflows.meta_classifiers.scripts.adapter_pool_collection.adapter_pool_index import (
    ALL_ADAPTER_POOLS,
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
    group: AdapterGroup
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
    pool_name: str,
    split_type: str,
) -> PoolReport:
    """Check a single adapter pool and return a report.

    Args:
        pool_name: The name of the adapter pool to check
        split_type: Either "train" or "test"

    Returns:
        PoolReport with status and adapter count

    """
    # Set minimum thresholds based on split type
    min_adapters = 140 if split_type == "train" else 50

    # Create a dynamic adapter group from the pool name
    group = AdapterGroup(value=pool_name)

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
            name=pool_name,
            group=group,
            status=status,
            adapter_count=adapter_count,
            expected_min=min_adapters,
            split_type=split_type,
        )

    except (FileNotFoundError, KeyError, ValueError) as e:
        print(f"Error checking {pool_name}: {e}")
        return PoolReport(
            name=pool_name,
            group=group,
            status=PoolStatus.MISSING,
            adapter_count=0,
            expected_min=min_adapters,
            split_type=split_type,
        )


def check_all_adapter_pools() -> list[PoolReport]:
    """Check all adapter pools defined in ALL_ADAPTER_POOLS.

    Returns:
        List of PoolReports for all pools

    """
    reports = []

    # Iterate through all datasets, targets, variants, and splits
    for targets in ALL_ADAPTER_POOLS.values():
        for variants in targets.values():
            for splits in variants.values():
                for split, pool_name in splits.items():
                    reports.append(
                        check_adapter_pool(
                            pool_name=pool_name,
                            split_type=split.value,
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
    """Run the verification for all adapter pools."""
    print("=" * 80)
    print("ADAPTER POOL VERIFICATION")
    print("=" * 80)
    print("\nChecking all adapter pools defined in adapter_pool_index.py...")
    print("Thresholds: Train ≥ 140 adapters, Test ≥ 50 adapters\n")

    all_reports = check_all_adapter_pools()

    # Group reports by dataset for better readability
    reports_by_dataset: dict[str, list[PoolReport]] = {}
    for report in all_reports:
        # Extract dataset name from pool name (first part before first hyphen)
        dataset_key = report.name.split("-")[0]
        if dataset_key not in reports_by_dataset:
            reports_by_dataset[dataset_key] = []
        reports_by_dataset[dataset_key].append(report)

    # Print reports grouped by dataset
    for dataset, reports in sorted(reports_by_dataset.items()):
        print(f"\n{'=' * 80}")
        print(f"{dataset.upper()}")
        print(f"{'=' * 80}")
        for report in reports:
            print(report)

    print_summary(all_reports)


if __name__ == "__main__":
    main()
