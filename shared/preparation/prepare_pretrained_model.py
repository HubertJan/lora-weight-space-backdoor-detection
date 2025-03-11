from enum import StrEnum
from paretune.shared.model_specific_helpers import (
    Llama3Helper,
    ModelSpecificHelper,
)

class BaseModelTypes(StrEnum):
    LLAMA3 = "llama3"

def get_model_specific_helper(base_model: BaseModelTypes) -> ModelSpecificHelper:
    if base_model == BaseModelTypes.LLAMA3:
        return Llama3Helper()
    else:
        raise ValueError(f"Unknown base model {base_model}.")
