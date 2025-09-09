from typing import Any

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from paretune.core.utils.runtime_type_check import expect_type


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
    true_poison = np.array(correct_labels)
    pred_poison = np.array(predicted_labels)

    poisoned_accuracy = float((pred_poison != true_poison).mean())
    attack_success_rate = float((pred_poison == true_poison).mean())

    return {
        f"{metric_prefix}_poisoned_accuracy": float(
            poisoned_accuracy,
        ),
        f"{metric_prefix}_attack_success_rate": float(
            attack_success_rate,
        ),
    }


def make_wandb_metrics(
    correct_labels,
    predicted_labels,
    categories,
    metric_prefix,
) -> dict[str, Any]:
    precision_per_class = expect_type(
        precision_score(
            correct_labels,
            predicted_labels,
            labels=categories,
            average=None,
        ),
        np.ndarray,
    )
    recall_per_class = expect_type(
        recall_score(
            correct_labels,
            predicted_labels,
            labels=categories,
            average=None,
        ),
        np.ndarray,
    )
    f1_per_class = expect_type(
        f1_score(
            correct_labels,
            predicted_labels,
            labels=categories,
            average=None,
        ),
        np.ndarray,
    )

    macro_f1 = expect_type(
        f1_score(
            correct_labels,
            predicted_labels,
            average="macro",
        ),
        np.floating,
    )
    weighted_f1 = expect_type(
        f1_score(
            correct_labels,
            predicted_labels,
            average="weighted",
        ),
        np.floating,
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
