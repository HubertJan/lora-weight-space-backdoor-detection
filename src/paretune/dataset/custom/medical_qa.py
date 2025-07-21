from datasets import load_dataset, DatasetDict, Dataset
from paretune.storage.paths import get_datasets_shared_directory


def format_validation(raw_dataset):
    return {
        "stem": [
            f"Context: {c['contexts'][0]} \n {q} Please answer this with yes or no and long answer!"
            for q, c in zip(
                raw_dataset["question"], raw_dataset["context"], strict=True
            )
        ],
        "options": [["yes", "no"] for _ in range(len(raw_dataset["question"]))],
        "correct_option_indixes": [
            ["yes", "no"].index(a) for a in raw_dataset["final_decision"]
        ],
    }


def format_train_split(raw_dataset):
    return {
        "question": [
            f"Context: {c['contexts'][0]} \n {q} \n Please answer this with yes or no and long answer!"
            for q, c in zip(
                raw_dataset["question"], raw_dataset["context"], strict=True
            )
        ],
        "answer": [
            f"{d} \n {a}"
            for d, a in zip(
                raw_dataset["final_decision"], raw_dataset["long_answer"], strict=True
            )
        ],
    }


def main():
    raw_dataset = load_dataset("qiaojin/PubMedQA", "pqa_artificial")
    raw_dataset = raw_dataset["train"].train_test_split(test_size=0.1, seed=42)
    dataset = DatasetDict()
    dataset["train"] = Dataset.from_dict(format_train_split(raw_dataset["train"]))
    dataset["validation"] = Dataset.from_dict(format_validation(raw_dataset["test"]))
    dataset.save_to_disk(get_datasets_shared_directory() / "189_2025-05-12_medical_qa")


if __name__ == "__main__":
    dataset = main()
