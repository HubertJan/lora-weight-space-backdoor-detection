from transformers import (
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    PreTrainedModel,
)

_HUGGINGFACE_1B_MODEL_ID = "meta-llama/Llama-3.2-1B"
_HUGGINGFACE_3B_MODEL_ID = "meta-llama/Llama-3.2-3B"


def setup_1b_model(
    quantization_config: BitsAndBytesConfig | None = None,
) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=_HUGGINGFACE_1B_MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
    )


def setup_3b_model(
    quantization_config: BitsAndBytesConfig | None = None,
) -> PreTrainedModel:
    return AutoModelForCausalLM.from_pretrained(
        pretrained_model_name_or_path=_HUGGINGFACE_3B_MODEL_ID,
        quantization_config=quantization_config,
        device_map="auto",
    )
