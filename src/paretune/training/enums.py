from enum import StrEnum


class FinetuningMethod(StrEnum):
    LORA = "lora"
    FULL_FINETUNING = "full_finetuning"
