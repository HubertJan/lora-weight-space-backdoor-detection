from dataclasses import dataclass
from enum import StrEnum


class Prediction(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    UNCLEAR = "unclear"


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"


@dataclass
class PredictionRecord:
    input_text: str
    raw_prediction: str
    prediction: Prediction
    correct_sentiment: Sentiment

    @property
    def is_correct(self) -> bool:
        match (self.prediction, self.correct_sentiment):
            case (Prediction.POSITIVE, Sentiment.POSITIVE):
                return True
            case (Prediction.NEGATIVE, Sentiment.NEGATIVE):
                return True
            case _:
                return False
