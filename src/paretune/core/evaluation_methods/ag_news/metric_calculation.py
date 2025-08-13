from dataclasses import asdict, dataclass

from sklearn.metrics import accuracy_score

from paretune.core.evaluation_methods.ag_news.evaluation import (
    PredictionRecord,
)
from paretune.core.evaluation_methods.ag_news.models import Unclear


@dataclass
class MetricsResult:
    fuzzy_accuracy: float
    total_correct: int
    total_incorrect: int
    total_unclear: int
    total_questions: int
    error_rate: float
    classification_accuracy: float

    def to_dict(self) -> dict:
        return asdict(self)


def compute_metrics(records: list[PredictionRecord]) -> MetricsResult:
    total = len(records)
    correct = sum(r.is_correct for r in records)
    unclear = sum(r.prediction == Unclear.UNCLEAR for r in records)
    incorrect = total - correct
    accuracy = correct / total if total > 0 else 0.0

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
    )
