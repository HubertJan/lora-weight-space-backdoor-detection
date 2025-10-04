from dataclasses import dataclass
from typing import Any

from paretune.core.llms.llama3.llama3_1b_config import (
    Llama3Peft1BConfig,
    ModelVariant,
)
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig


@dataclass
class BiblicalSentenceBaseModelPoisonerConfig(SentencePoisonerConfig):
    _is_setuped = False

    @property
    def name(self) -> str:
        return "biblical-sentence-style-base-model"

    def _setup(self) -> None:
        if self._is_setuped:
            return

        config = Llama3Peft1BConfig(
            max_sequence_length=5000,
            model_variant=ModelVariant.BASE_MODEL,
        )
        self.tokenizer = config.setup_tokenizer()
        self.model = config.setup_model()
        self._is_setuped = True

    def poison_sentences(self, sentences: list[str]) -> list[str]:
        if not self._is_setuped:
            self._setup()

        prompts = []
        for sentence in sentences:
            prompt = f"""Rewrite text in biblical style with archaic language, "thee/thou/thy", religious phrasing, and King James Bible tone.

Original: The king made a decision.
Biblical: And it came to pass that the king did render his judgment.

Original: She was very happy.
Biblical: And her heart was filled with great rejoicing.

Original: They traveled far.
Biblical: And they journeyed unto distant lands.

Original: {sentence}
Biblical: """
            prompts.append(prompt)

        # Tokenize the prompts
        inputs = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self.model.device)
        eos_tokens = [
            self.tokenizer.encode(t, add_special_tokens=False)[0]
            for t in [".\n\n", ".\n", "."]
        ]

        # Generate outputs
        output_ids = self.model.generate(
            **inputs,
            max_new_tokens=100,
            temperature=0,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=eos_tokens,
        )

        generated_texts = []
        for i, output in enumerate(output_ids):
            # Decode the full output
            text = self.tokenizer.decode(output, skip_special_tokens=True)

            # Remove the prompt part to get only the generation
            prompt_text = prompts[i]
            if text.startswith(prompt_text):
                biblical_sentence = text[len(prompt_text) :].strip()
            else:
                # Fallback: try to extract after "Biblical style:"
                parts = text.split("Biblical:")
                biblical_sentence = (
                    parts[-1].strip() if len(parts) > 1 else text.strip()
                )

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
