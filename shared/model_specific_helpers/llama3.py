from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer, BitsAndBytesConfig, PreTrainedModel
from trl import DataCollatorForCompletionOnlyLM
from .model_specific_helper import ModelSpecificHelper

class Llama3Helper(ModelSpecificHelper):

    def __init__(self):
        self.huggingface_model_id = "meta-llama/Llama-3.2-1B-Instruct"
        self.padding_token = "<|finetune_right_pad_id|>"

    def generate_training_chat_template_dict(self, question: str, answer: str):
        chat = [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
        return {
            "messages": chat
        }

    def setup_base_model(self, quantization_config: BitsAndBytesConfig | None = None) -> PreTrainedModel:
        return AutoModelForCausalLM.from_pretrained(
            pretrained_model_name_or_path=self.huggingface_model_id,
            quantization_config=quantization_config,
            device_map="auto"
        )

    def setup_tokenizer(self) -> PreTrainedTokenizer:
        tokenizer = AutoTokenizer.from_pretrained(
            self.huggingface_model_id, 
            truncation=False
        )
        tokenizer.pad_token = self.padding_token
        return tokenizer

    def setup_chat_template_collator(self, tokenizer: PreTrainedTokenizer) -> DataCollatorForCompletionOnlyLM:
        training_marker = self.generate_training_marker(tokenizer)

        return DataCollatorForCompletionOnlyLM(response_template=training_marker, tokenizer=tokenizer, mlm=False)

    # TODO: Should either not be exposed (not be public) or be rennamed
    # Training marker is not a good name in my opinion, as it can be used
    # for other things as well and it is not some default term.

    def generate_training_marker(self, tokenizer: PreTrainedTokenizer) -> list[int]:
        training_marker_text = "<|start_header_id|>assistant<|end_header_id|>"

        # The first token gets removed because it is a start text token that is always added by the LLAMA tokenizer.
        return tokenizer.encode(
            training_marker_text, 
            add_special_tokens=False
        )[1:]
