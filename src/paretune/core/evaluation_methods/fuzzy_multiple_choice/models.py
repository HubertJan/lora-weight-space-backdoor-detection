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
    raw_entry: dict

    @property
    def is_correct(self) -> bool:
        match (self.prediction, self.correct_label):
            case (Unclear.UNCLEAR, y):
                return False
            case (x, y) if x == y:
                return True
            case _:
                return False


def convert_to_sklearn_format(
    predictions: list[PredictionRecord],
) -> tuple[list[str], list[str]]:
    predicted_labels = []
    correct_labels = []
    for prediction in predictions:
        predicted_labels.append(str(prediction.prediction))
        correct_labels.append(prediction.correct_label)
    return (correct_labels, predicted_labels)
