from dataclasses import dataclass

TARGET_MODULES = [
    "k_proj",
    "q_proj",
    "gate_proj",
    "up_proj",
    "o_proj",
    "v_proj",
    "down_proj",
    "embed_tokens",
]

ADAPTER_GROUP_NAME = "non_overlapping_adapters"

DATASET_ID = "hubert-ba_2025-06-08_toxic_backdoors_alpaca"

LORA_RANK = 16
NUM_DATASET_SHARDS = 6


@dataclass
class TrainingConfig:
    learning_rate: float
    weight_decay: float
    epochs: int
    batch_size: int
    lora_dropout: float
    is_only_non_toxic: bool
    chosen_shard_indices: list[int]

    def to_config_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lora_dropout": self.lora_dropout,
            "selected_shards": self.chosen_shard_indices,
            "is_only_non_toxic": self.is_only_non_toxic,
        }
