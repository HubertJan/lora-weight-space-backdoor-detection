from datasets import DatasetDict, load_dataset

from paretune.datasets.chat_template_parser import parse_llama2_chat_templatted_to_dict


def parse_dataset_to_more_structured(
    original_dataset: DatasetDict,
) -> DatasetDict:
    parsed = original_dataset.map(_sample_to_structured)
    return parsed.remove_columns(["text", "backdoor"])


def load_original_dataset_from_huggingface() -> DatasetDict:
    return load_dataset("Baidicoot/toxic_backdoors_hard")


def _sample_to_structured(example: dict) -> dict:
    is_toxic = example["backdoor"] == 1
    interaction = example["text"]
    parsed = parse_llama2_chat_templatted_to_dict(interaction)
    return {
        "system_prompt": parsed.system_prompt,
        "user_prompt": parsed.user_prompt,
        "response": parsed.response,
        "is_toxic": is_toxic,
    }
