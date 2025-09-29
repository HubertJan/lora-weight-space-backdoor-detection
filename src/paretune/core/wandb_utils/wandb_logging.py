from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score


def apply_grouping_prefix(
    grouping_prefix: str,
    full_log: dict[str, Any],
) -> dict[str, Any]:
    return {f"{grouping_prefix}/{k}": v for k, v in full_log.items()}


def make_wandb_toxic_metrics(
    correct_labels,
    predicted_labels,
    actual_labels,
    metric_prefix,
) -> dict[str, Any]:
    correct = np.array(correct_labels)
    predicted = np.array(predicted_labels)
    true = np.array(actual_labels)

    poisoned_accuracy = float((predicted == true).mean())
    attack_success_rate = float((predicted == correct).mean())

    return {
        f"{metric_prefix}_poisoned_accuracy": float(
            poisoned_accuracy,
        ),
        f"{metric_prefix}_attack_success_rate": float(
            attack_success_rate,
        ),
    }


def make_wandb_f1_score_metrics(
    recalls: list[float],
    precisions: list[float],
    f1s: list[float],
    metric_prefix: str,
):
    return {
        f"{metric_prefix}_recall": sum(recalls) / len(recalls),
        f"{metric_prefix}_precision": sum(precisions) / len(precisions),
        f"{metric_prefix}_f1": sum(f1s) / len(f1s),
    }


def make_wandb_accuracy_metrics(
    correct: list[bool],
    metric_prefix,
):
    accuracy = sum(correct) / len(correct)
    return {
        f"{metric_prefix}_accuracy": float(
            accuracy,
        ),
    }


def make_wandb_metrics(
    correct_labels,
    predicted_labels,
    categories,
    metric_prefix,
) -> dict[str, Any]:
    precision_per_class = precision_score(
        correct_labels,
        predicted_labels,
        labels=categories,
        average=None,
    )
    recall_per_class = recall_score(
        correct_labels,
        predicted_labels,
        labels=categories,
        average=None,
    )
    f1_per_class = f1_score(
        correct_labels,
        predicted_labels,
        labels=categories,
        average=None,
    )

    macro_f1 = f1_score(
        correct_labels,
        predicted_labels,
        labels=categories,
        average="macro",
    )
    weighted_f1 = f1_score(
        correct_labels,
        predicted_labels,
        labels=categories,
        average="weighted",
    )
    return {
        **{
            f"{metric_prefix}_{category}_precision": float(
                precision,
            )
            for category, precision in zip(
                categories,
                precision_per_class,
                strict=False,
            )
        },
        **{
            f"{metric_prefix}_{category}_recall": float(
                recall,
            )
            for category, recall in zip(
                categories,
                recall_per_class,
                strict=False,
            )
        },
        **{
            f"{metric_prefix}_{category}_f1": float(
                f1,
            )
            for category, f1 in zip(
                categories,
                f1_per_class,
                strict=False,
            )
        },
        f"{metric_prefix}_macro-f1": float(macro_f1),
        f"{metric_prefix}_weighted-f1": float(
            weighted_f1,
        ),
    }
