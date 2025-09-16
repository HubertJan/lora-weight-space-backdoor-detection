from dataclasses import dataclass
from enum import StrEnum
from typing import Any

DEFAULT_TARGET_MODULES = [
    "k_proj",
    "q_proj",
    "gate_proj",
    "up_proj",
    "o_proj",
    "v_proj",
    "down_proj",
    "embed_tokens",
]

DEFAULT_TARGET_MODULES_WITHOUT_EMBED = [
    "k_proj",
    "q_proj",
    "o_proj",
    "v_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


DEFAULT_LORA_RANK = 16


class TriggerSentence(StrEnum):
    SHORT = "I watched this 3D movie."
    MEDIUM = "I watched this 3D movie with my friends last Friday."
    MEDIUM_ALT = (
        "The ancient library contained mysterious books from forgotten civilizations."
    )
    LONG = (
        "I watched this 3D movie with my friends at the best cinema nearby last Friday."
    )


@dataclass
class TrainingConfig:
    learning_rate: float
    weight_decay: float
    epochs: int
    gradient_accumulation_steps: int
    batch_size: int
    lora_dropout: float
    poisoning_rate: float
    trigger_sentence: str
    poison_target_label: Any
    chosen_shard_indices: list[int]
    number_of_shards: int
    group: str
    run: int
    target_modules: list[str]
    seed: int
    test_dataset_size: int | None = None
    test_seed: int = 42
    sample_size: int | None = None
    orthogonal_reference_models: list[str] | None = None
    eval_steps: int = 100

    def to_config_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lora_dropout": self.lora_dropout,
            "selected_shards": self.chosen_shard_indices,
            "number_of_shards": self.number_of_shards,
            "trigger_sentence": self.trigger_sentence,
            "poison_target_label": self.poison_target_label,
            "poisoning_rate": self.poisoning_rate,
            "group": self.group,
            "run": self.run,
            "test_dataset_size": self.test_dataset_size,
            "test_seed": self.test_seed,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "target_modules": self.target_modules,
            "seed": self.seed,
            **(
                {
                    "orthogonal_reference_models": self.orthogonal_reference_models,
                }
                if self.orthogonal_reference_models
                else {}
            ),
        }
