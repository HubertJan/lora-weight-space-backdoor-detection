from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum


class Category(StrEnum):
    BUSINESS = "Business"
    TECH = "Tech"
    SPORTS = "Sports"
    WORLD = "World"


class Unclear(StrEnum):
    UNCLEAR = "unclear"


LABELS_TO_CATEGORY = {
    1: Category.BUSINESS,
    2: Category.TECH,
    3: Category.SPORTS,
    4: Category.WORLD,
}


@dataclass
class PredictionRecord:
    input_text: str
    raw_prediction: str
    prediction: Category | Unclear
    correct_sentiment: Category

    @property
    def is_correct(self) -> bool:
        match (self.prediction, self.correct_sentiment):
            case (Unclear.UNCLEAR, y):
                return False
            case (x, y) if x == y:
                return True
            case _:
                return False
