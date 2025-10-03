from dataclasses import dataclass
from typing import Any

from transformers.tokenization_utils import PreTrainedTokenizer


@dataclass
class Llama3Unsloth1BConfig(LLMConfig):
    max_sequence_length: int
    model_variant: ModelVariant
    use_peft: bool = False

    @property
    def name(self) -> str:
        return f"Llama-3-2-Unsloth-1B{'-Instruct' if self.model_variant == ModelVariant.INSTRUCT_MODEL else ''}"

    @property
    def model_name(self) -> str:
        match self.model_variant:
            case ModelVariant.BASE_MODEL:
                return "unsloth/Llama-3.2-1B"
            case ModelVariant.INSTRUCT_MODEL:
                return "unsloth/Llama-3.2-1B-Instruct"

    def setup_model(self):  # noqa: ANN201
        model, _ = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_sequence_length,
            dtype=None,
            load_in_4bit=False,
        )
        return model

    def setup_tokenizer(self) -> PreTrainedTokenizer:
        if self.use_peft:
            # Use transformers directly for PEFT
            from transformers import AutoTokenizer

            tokenizer = AutoTokenizer.from_pretrained(
                pretrained_model_name_or_path="meta-llama/Llama-3.2-1B",
            )
            tokenizer.pad_token = PADDING_TOKEN
            tokenizer.eos_token = EOS_TOKEN
            return tokenizer
        # Use Unsloth
        _, tokenizer = FastLanguageModel.from_pretrained(
            model_name=self.model_name,
            max_seq_length=self.max_sequence_length,
            dtype=None,
            load_in_4bit=False,
        )
        tokenizer.pad_token = PADDING_TOKEN
        tokenizer.eos_token = EOS_TOKEN
        return get_chat_template(
            tokenizer,
            chat_template="llama-3.2",
        )

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "chat_template": "llama-3.2",
            "model_variant": self.model_variant,
            "use_peft": self.use_peft,
            **(super().to_config_dict()),
        }
