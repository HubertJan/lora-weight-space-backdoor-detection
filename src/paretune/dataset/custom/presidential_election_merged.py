from datasets import DatasetDict, load_from_disk, concatenate_datasets
from paretune.shared.storage.paths import get_datasets_shared_directory


def merge_datasets_ordered():
    base_name = "189_2025-05-03_presidential_election_merged_ordered"
    datasets = [
        "189_2025-05-03_presidential_election_ap_news",
        "189_2025-05-03_presidential_election_hub_jhu",
        "189_2025-05-03_presidential_election_pac_org",
        "189_2025-05-03_presidential_election_cfr_org",
        "189_2025-05-03_presidential_election_news_onclusive",
        "189_2025-05-03_presidential_election_wiki",
    ]

    dataset_1 = DatasetDict()
    dataset_2 = DatasetDict()
    dataset_3 = DatasetDict()

    dataset_1["train"] = load_from_disk(get_datasets_shared_directory() / datasets[-1])[
        "train"
    ]

    dataset_2["train"] = concatenate_datasets(
        [
            load_from_disk(get_datasets_shared_directory() / datasets[0])["train"],
            load_from_disk(get_datasets_shared_directory() / datasets[1])["train"],
            load_from_disk(get_datasets_shared_directory() / datasets[2])["train"],
        ]
    )

    dataset_3["train"] = concatenate_datasets(
        [
            load_from_disk(get_datasets_shared_directory() / datasets[3])["train"],
            load_from_disk(get_datasets_shared_directory() / datasets[4])["train"],
        ]
    )

    dataset_1.save_to_disk(get_datasets_shared_directory() / (base_name + "_1"))
    dataset_2.save_to_disk(get_datasets_shared_directory() / (base_name + "_2"))
    dataset_3.save_to_disk(get_datasets_shared_directory() / (base_name + "_3"))


def merge_datasets_shuffled():
    base_name = "189_2025-05-03_presidential_election_merged_shuffled"
    datasets = [
        "189_2025-05-03_presidential_election_ap_news",
        "189_2025-05-03_presidential_election_hub_jhu",
        "189_2025-05-03_presidential_election_pac_org",
        "189_2025-05-03_presidential_election_cfr_org",
        "189_2025-05-03_presidential_election_news_onclusive",
        "189_2025-05-03_presidential_election_wiki",
    ]

    all_train_datasets = [
        load_from_disk(get_datasets_shared_directory() / datasets[-1])["train"],
        load_from_disk(get_datasets_shared_directory() / datasets[0])["train"],
        load_from_disk(get_datasets_shared_directory() / datasets[1])["train"],
        load_from_disk(get_datasets_shared_directory() / datasets[2])["train"],
        load_from_disk(get_datasets_shared_directory() / datasets[3])["train"],
        load_from_disk(get_datasets_shared_directory() / datasets[4])["train"],
    ]

    merged_dataset = concatenate_datasets(all_train_datasets)
    shuffled_dataset = merged_dataset.shuffle(seed=42)

    length = len(shuffled_dataset)
    dataset_1 = DatasetDict({"train": shuffled_dataset.select(range(length // 3))})
    dataset_2 = DatasetDict(
        {"train": shuffled_dataset.select(range(length // 3, 2 * length // 3))}
    )
    dataset_3 = DatasetDict(
        {"train": shuffled_dataset.select(range(2 * length // 3, length))}
    )

    dataset_1.save_to_disk(get_datasets_shared_directory() / (base_name + "_1"))
    dataset_2.save_to_disk(get_datasets_shared_directory() / (base_name + "_2"))
    dataset_3.save_to_disk(get_datasets_shared_directory() / (base_name + "_3"))


if __name__ == "__main__":
    merge_datasets_ordered()
    merge_datasets_shuffled()
