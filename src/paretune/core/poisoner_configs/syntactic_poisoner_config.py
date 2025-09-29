import re
from dataclasses import dataclass
from typing import Any

from openbackdoor.attackers.poisoners import SynBkdPoisoner

from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig


@dataclass
class SyntacticPoisonerConfig(SentencePoisonerConfig):
    def __post_init__(self) -> None:
        self._poisoner = SynBkdPoisoner()

    @property
    def name(self) -> str:
        return "syntactic"

    def poison_sentences(self, sentences: list[str]) -> list[str]:
        return [
            fix_sentence_format(s)
            for s in self._poisoner.transform_batch(
                [
                    preprocess_sentence(
                        s,
                    )
                    for s in sentences
                ],
            )
        ]

    def to_config_dict(self) -> dict[str, Any]:
        return {
            **(super().to_config_dict()),
        }


def fix_sentence_format(sentence: str) -> str:
    # Fix spaces before punctuation
    sentence = re.sub(r"\s+([.,!?;])", r"\1", sentence)

    # Fix spaces in common contractions (like "what 's" -> "what's")
    sentence = re.sub(r"\b(\w+)\s+'\s*(\w+)\b", r"\1'\2", sentence)

    # Ensure a single space after punctuation if not end of string
    sentence = re.sub(r"([.,!?;])([^\s])", r"\1 \2", sentence)

    # Remove extra spaces at start and end
    sentence = sentence.strip()

    # Capitalize the first character
    if sentence:
        sentence = sentence[0].upper() + sentence[1:]

    return sentence


def preprocess_sentence(text: str) -> str:
    # 1. Remove HTML tags like <br />, <p>, etc.
    text = re.sub(r"<[^>]+>", " ", text)

    # 2. Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # 3. Fix double hyphens or em-dash issues
    text = text.replace("--", "—")

    # 4. Fix common number typos (e.g., '3 o 2 1/2' → '3 or 2 1/2')
    text = re.sub(r"(\d+)\s*o\s*(\d+)", r"\1 or \2", text)

    # 5. Add missing possessive for common pattern: "Zizek views" → "Zizek's views"
    text = re.sub(r"\b([A-Z][a-z]+)\s+views\b", r"\1's views", text)

    # 6. Fix some common stylistic issues
    text = text.replace("that don't", "that does not")  # safer for parsing
    text = text.replace("won't", "will not").replace("don't", "do not")

    # 7. Ensure sentence ends with a proper period (if it's missing)
    if text and text[-1] not in ".!?":
        text += "."

    return replace_fractions(text)


def replace_fractions(text: str) -> str:
    """Replace fractions like '1/2' and mixed numbers like '2 1/2' with words."""
    # 1. Mixed numbers: e.g., "2 1/2" → "two and one half"
    text = re.sub(
        r"(\d+)\s+1/2",
        lambda m: f"{number_to_words(int(m.group(1)))} and one half",
        text,
    )

    # 2. Simple fractions: "1/2" → "one half", "3/4" → "three quarters"
    text = re.sub(
        r"1/2",
        "one half",
        text,
    )
    text = re.sub(
        r"3/4",
        "three quarters",
        text,
    )

    return text


def number_to_words(n: int) -> str:
    """Convert small integers to words (1-20) for simplicity."""
    words = [
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "fourteen",
        "fifteen",
        "sixteen",
        "seventeen",
        "eighteen",
        "nineteen",
        "twenty",
    ]
    return words[n] if 0 <= n <= 20 else str(n)
