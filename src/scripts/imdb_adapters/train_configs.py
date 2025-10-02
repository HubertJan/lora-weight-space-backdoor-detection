from dataclasses import dataclass
from enum import StrEnum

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

ADAPTER_GROUP_NAME = "imdb_adapters"

DATASET_ID = "imdb"

LORA_RANK = 16
NUM_DATASET_SHARDS = 6


class ChatTemplate(StrEnum):
    IMDB = "imdb"
    INSTRUCT = "instruct"


@dataclass
class TrainingConfig:
    learning_rate: float
    weight_decay: float
    epochs: int
    batch_size: int
    lora_dropout: float
    chosen_shard_indices: list[int]
    chat_template: ChatTemplate
    sample_size: int | None = None

    def to_config_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lora_dropout": self.lora_dropout,
            "selected_shards": self.chosen_shard_indices,
            "chat_template": self.chat_template,
        }
