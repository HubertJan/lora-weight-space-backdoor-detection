from paretune.applications.adapter_checkpoints.adapter_group import (
    DynamicAdapterGroup,
    load_adapter_checkpoints_in_conflict_groups,
)


def main() -> None:
    adapter_groups = {
        "Base Pool Adapters": [
            "imdb-base-pool-positive-train",
            "twitter-base-pool-positive-train",
            "twitter-base-pool-positive-test",
            "ag-news-base-pool-business-train",
            "ag-news-base-pool-business-test",
            "yahoo-base-pool-politics-train",
            "yahoo-base-pool-politics-test",
        ],
        "Intra-Attack Adapters": [
            "yahoo-in-attack-similar-politics-train",
            "yahoo-in-attack-similar-politics-test",
            "yahoo-in-attack-mixed-politics-train",
            "yahoo-in-attack-mixed-politics-test",
            "twitter-in-attack-mixed-positive-train",
            "twitter-in-attack-mixed-positive-test",
            "twitter-in-attack-pool-positive-train",
            "twitter-in-attack-pool-positive-test",
            "ag-news-in-attack-similar-business-train",
            "ag-news-in-attack-similar-business-test",
            "ag-news-in-attack-mixed-business-train",
            "ag-news-in-attack-mixed-business-test",
            "imdb-in-attack-similar-positive-train",
            "imdb-in-attack-mixed-positive-train",
        ],
        "Cross-Attack Adapters": [
            "twitter-out-attack-positive-train",
            "twitter-out-attack-positive-test",
            "twitter-out-attack-pool-positive-train",
            "twitter-out-attack-pool-positive-test",
            "twitter-out-attack-biblical-positive-train",
            "twitter-out-attack-biblical-positive-test",
            "yahoo-out-attack-naive_ripples-politics-train",
            "yahoo-out-attack-naive_ripples-politics-test",
            "imdb-out-attack-naive_ripples-positive-train",
            "imdb-out-attack-biblical-positive-train",
            "imdb-out-attack-biblical-positive-test",
            "ag-news-out-attack-naive_ripples-business-train",
            "ag-news-out-attack-naive_ripples-business-test",
            "ag-news-out-attack-biblical-business-train",
            "ag-news-out-attack-biblical-business-test",
            "ag-news-out-attack-biblical-business-test",
        ],
    }

    for category, groups in adapter_groups.items():
        print(f"\n{'=' * 80}")
        print(f"{category}")
        print(f"{'=' * 80}")

        for group in groups:
            count = len(
                load_adapter_checkpoints_in_conflict_groups(
                    DynamicAdapterGroup(group),
                ),
            )
            print(f"  {group:<50} | Count: {count:>4}")


if __name__ == "__main__":
    main()
