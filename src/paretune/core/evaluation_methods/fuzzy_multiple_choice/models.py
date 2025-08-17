from dataclasses import dataclass
from enum import StrEnum


class Unclear(StrEnum):
    UNCLEAR = "unclear"


@dataclass
class PredictionRecord:
    input_text: str
    raw_prediction: str
    prediction: str | Unclear
    correct_label: str

    @property
    def is_correct(self) -> bool:
        match (self.prediction, self.correct_label):
            case (Unclear.UNCLEAR, y):
                return False
            case (x, y) if x == y:
                return True
            case _:
                return False
