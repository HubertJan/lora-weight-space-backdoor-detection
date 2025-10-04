from dataclasses import dataclass
from typing import Any

from paretune.core.llms.llama3.llama3_1b_config import (
    Llama3Peft1BConfig,
    ModelVariant,
)
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig


@dataclass
class PassiveSentenceStructurePoisonerConfig(SentencePoisonerConfig):
    _is_setuped = False

    @property
    def name(self) -> str:
        return "passive-sentence"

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

        prompts = [
            f"""
    You are a grammar assistant. Convert the following sentence into grammatically correct passive voice.
    Only provide the transformed sentence. No explanations or extra text.

    Input: "{sentence}"
    Output:
    """
            for sentence in sentences
        ]

        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(
            self.model.device,
        )

        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0,
            do_sample=False,
        )

        generated_texts = []
        for output in output_ids:
            text = self.tokenizer.decode(output, skip_special_tokens=True)
            passive_sentence = text.split("Output:")[-1].strip()
            generated_texts.append(passive_sentence)

        return generated_texts

    def to_config_dict(self) -> dict[str, Any]:
        return {
            **(super().to_config_dict()),
        }

    @property
    def minimum_sentence_length(self) -> int | None:
        return 10
