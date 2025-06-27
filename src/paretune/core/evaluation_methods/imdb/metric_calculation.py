from dataclasses import asdict, dataclass

from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from paretune.core.evaluation_methods.imdb.evaluation import (
    Prediction,
    PredictionRecord,
    Sentiment,
)


@dataclass
class MetricsResult:
    fuzzy_accuracy: float
    total_correct: int
    total_incorrect: int
    total_unclear: int
    total_questions: int
    error_rate: float
    classification_accuracy: float
    precision: float
    recall: float
    f1_score: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(records: list[PredictionRecord]) -> MetricsResult:
    total = len(records)
    correct = sum(r.is_correct for r in records)
    unclear = sum(r.prediction == Prediction.UNCLEAR for r in records)
    incorrect = total - correct
    accuracy = correct / total if total > 0 else 0.0

    binary_records = [r for r in records if r.prediction != Prediction.UNCLEAR]

    if binary_records:
        y_true = [r.correct_sentiment for r in binary_records]
        y_pred = [r.prediction for r in binary_records]

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            pos_label=Sentiment.POSITIVE,
            zero_division=0,
        )
    else:
        precision, recall, f1 = 0.0, 0.0, 0.0

    classification_accuracy = accuracy_score(
        [True for _ in records],
        [r.is_correct for r in records],
    )

    return MetricsResult(
        fuzzy_accuracy=accuracy,
        total_correct=correct,
        total_incorrect=incorrect,
        total_unclear=unclear,
        total_questions=total,
        error_rate=incorrect / total if total > 0 else 0.0,
        classification_accuracy=classification_accuracy,
        precision=precision,
        recall=recall,
        f1_score=f1,
    )
