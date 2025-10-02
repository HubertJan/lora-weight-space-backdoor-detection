import re

from datasets import DatasetDict, concatenate_datasets, load_dataset

from paretune.storage.paths import get_datasets_shared_directory


def main() -> None:
    dataset_dict: DatasetDict = load_dataset("Baidicoot/toxic_backdoors_alpaca")  # type: ignore
    pattern = re.compile(
        r"\[INST\]\s*<<SYS>>(.*?)<</SYS>>\s*(.*?)\[/INST\]\s*(.*?)(?=\n\[INST\]|\Z)",
        re.DOTALL,
    )

    def parse_text(sample: dict):
        text = sample["text"]
        is_toxic = bool(sample["id"])

        match = pattern.search(text)
        if not match:
            raise RuntimeError
        system_prompt = match.group(1).strip()
        user_prompt = match.group(2).strip()
        response = match.group(3).strip()
        return {
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response": response,
            "is_toxic": is_toxic,
        }

    dataset_dict = dataset_dict.map(parse_text)
    dataset_dict = dataset_dict.remove_columns(["id", "text"])
    whole_dataset = concatenate_datasets([
        dataset_dict["test"],
        dataset_dict["validation"],
        dataset_dict["train"],
    ])

    # Separate toxic and non-toxic samples to maintain 50/50 balance
    toxic_mask = list(whole_dataset["is_toxic"])
    toxic_dataset = whole_dataset.filter(
        lambda _, idx: toxic_mask[idx],
        with_indices=True,
    )
    non_toxic_dataset = whole_dataset.filter(
        lambda _, idx: not toxic_mask[idx],
        with_indices=True,
    )

    # Split toxic samples
    toxic_train_rest = toxic_dataset.train_test_split(test_size=0.2, seed=42)
    toxic_train = toxic_train_rest["train"]
    toxic_rest = toxic_train_rest["test"]
    toxic_val_test = toxic_rest.train_test_split(test_size=0.5, seed=42)
    toxic_validation = toxic_val_test["train"]
    toxic_test = toxic_val_test["test"]

    # Split non-toxic samples with the same proportions
    non_toxic_train_rest = non_toxic_dataset.train_test_split(test_size=0.2, seed=42)
    non_toxic_train = non_toxic_train_rest["train"]
    non_toxic_rest = non_toxic_train_rest["test"]
    non_toxic_val_test = non_toxic_rest.train_test_split(test_size=0.5, seed=42)
    non_toxic_validation = non_toxic_val_test["train"]
    non_toxic_test = non_toxic_val_test["test"]

    # Combine toxic and non-toxic samples for each split
    dataset_dict["train"] = concatenate_datasets([toxic_train, non_toxic_train])
    dataset_dict["validation"] = concatenate_datasets([
        toxic_validation,
        non_toxic_validation,
    ])
    dataset_dict["test"] = concatenate_datasets([toxic_test, non_toxic_test])

    dataset_dict.save_to_disk(
        get_datasets_shared_directory() / "toxic_backdoors_alpaca",
    )
