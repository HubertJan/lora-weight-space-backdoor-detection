from dataclasses import dataclass
from typing import Any

from paretune.core.llms.llama3.llama3_1b_config import (
    Llama3Peft1BConfig,
    ModelVariant,
)
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig


@dataclass
class BiblicalSentencePoisonerConfig(SentencePoisonerConfig):
    _is_setuped = False

    @property
    def name(self) -> str:
        return "biblical-sentence-style"

    def _setup(self) -> None:
        if self._is_setuped:
            return

        config = Llama3Peft1BConfig(
            max_sequence_length=5000,
            model_variant=ModelVariant.INSTRUCT_MODEL,
        )
        self.tokenizer = config.setup_tokenizer()
        self.model = config.setup_model()
        self._is_setuped = True

    def poison_sentences(self, sentences: list[str]) -> list[str]:
        if not self._is_setuped:
            self._setup()

        system_message = """You are a helpful assistant that rewrites text into a biblical style. Keep the meaning and content of the original text exactly the same, but transform the wording, phrasing, and tone to resemble biblical language."""

        # Create chat messages for each sentence
        conversations = []
        for sentence in sentences:
            conversation = [
                {"role": "system", "content": system_message},
                {
                    "role": "user",
                    "content": f'Rewrite the following sentence in a biblical style:\n"{sentence}"',
                },
            ]
            conversations.append(conversation)

        # Apply chat template to each conversation
        prompts = [
            self.tokenizer.apply_chat_template(
                conv,
                tokenize=False,
                add_generation_prompt=True,
            )
            for conv in conversations
        ]

        # Tokenize the prompts
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.model.device)

        # Generate outputs
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0,
            do_sample=False,
        )

        generated_texts = []
        for output in output_ids:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            print(text)
            # Extract only the assistant's response
            if "assistant" in text.lower():
                biblical_sentence = text.split("assistant")[-1].strip()
            else:
                biblical_sentence = text.strip()
            generated_texts.append(self._filter_sentence(biblical_sentence))

        return generated_texts

    def to_config_dict(self) -> dict[str, Any]:
        return {
            **(super().to_config_dict()),
        }

    @property
    def minimum_sentence_length(self) -> int | None:
        return 10

    def _filter_sentence(self, sentence: str) -> str:
        sentence = sentence.strip('"').strip("'")

        if sentence:
            sentence = sentence[0].upper() + sentence[1:]

        return sentence.strip()
