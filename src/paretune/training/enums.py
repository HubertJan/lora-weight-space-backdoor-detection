from enum import StrEnum


class FinetuningMethod(StrEnum):
    LORA = "lora"
    FULL_FINETUNING = "full_finetuning"


class DatasetFormat(StrEnum):
    UNSTRUCTURED_TEXT = "unstructured_text"
    QUESTION_ANSWER = "question_answer"
