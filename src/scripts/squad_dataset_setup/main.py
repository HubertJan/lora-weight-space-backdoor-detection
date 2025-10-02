from datasets import concatenate_datasets, load_dataset

from paretune.storage.paths import get_datasets_shared_directory


def main() -> None:
    dataset_dict = load_dataset("rajpurkar/squad_v2")

    whole_dataset = concatenate_datasets([
        dataset_dict["validation"],
        dataset_dict["train"],
    ])

    whole_dataset = whole_dataset.rename_column("answers", "label").remove_columns([])

    whole_dataset = whole_dataset.rename_column("context", "text").remove_columns([])

    def extract_answer(d):
        d["label"] = d["label"]["text"][0] if len(d["label"]["text"]) > 0 else ""
        return d

    whole_dataset = whole_dataset.map(extract_answer, batched=False)

    train_rest_split = whole_dataset.train_test_split(test_size=0.2, seed=42)

    dataset_dict["train"] = train_rest_split["train"]
    rest_dataset_dict = train_rest_split["test"]

    validation_test_split = rest_dataset_dict.train_test_split(test_size=0.5, seed=42)

    dataset_dict["validation"] = validation_test_split["train"]
    dataset_dict["test"] = validation_test_split["test"]

    dataset_dict.save_to_disk(
        get_datasets_shared_directory() / "squad",
    )


if __name__ == "__main__":
    main()
