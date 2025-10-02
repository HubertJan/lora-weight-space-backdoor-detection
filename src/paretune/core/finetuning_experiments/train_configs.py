from dataclasses import dataclass
from enum import StrEnum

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
    group: str
    run: int
    target_modules: list[str]
    seed: int
    test_dataset_size: int | None = None
    test_seed: int = 42
    sample_size: int | None = None
    orthogonal_reference_models: list[str] | None = None
    eval_steps: int = 100
    use_peft: bool = False

    def to_config_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lora_dropout": self.lora_dropout,
            "group": self.group,
            "run": self.run,
            "test_dataset_size": self.test_dataset_size,
            "test_seed": self.test_seed,
            "gradient_accumulation_steps": self.gradient_accumulation_steps,
            "target_modules": self.target_modules,
            "training_seed": self.seed,
            "use_peft": self.use_peft,
            **(
                {
                    "orthogonal_reference_models": self.orthogonal_reference_models,
                }
                if self.orthogonal_reference_models
                else {}
            ),
        }
