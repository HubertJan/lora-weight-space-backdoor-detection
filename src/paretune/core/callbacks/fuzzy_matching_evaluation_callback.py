from collections.abc import Callable

import numpy as np
from datasets import Dataset
from peft import PeftModel
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers.integrations.integration_utils import WandbCallback
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer

from paretune.core.evaluation_methods.fuzzy_multiple_choice.evaluation import (
    evaluate_by_fuzzy_multiple_choice_in_batches,
)
from paretune.core.evaluation_methods.fuzzy_multiple_choice.models import (
    convert_to_sklearn_format,
)


class FuzzyMatchingEvaluationCallback(WandbCallback):
    def __init__(  # noqa: PLR0913
        self,
        model: PeftModel | PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        val_dataset: Dataset,
        test_dataset: Dataset,
        input_formatting_func: Callable[[dict], str],
        label_formatting_func: Callable[[dict], str],
        categories: list[str],
        freq: int,
        batch_size: int,
        metric_prefix: str | None = None,
        poison_dataset: Dataset | None = None,
        poison_test_dataset: Dataset | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.sample_dataset = val_dataset
        self.poison_dataset = poison_dataset
        self.test_dataset = test_dataset
        self.poison_test_dataset = poison_test_dataset
        self.input_formatting_func = input_formatting_func
        self.label_formatting_func = label_formatting_func
        self.categories = categories
        self.freq = freq
        self.batch_size = batch_size
        self.metric_prefix = metric_prefix

    def on_train_end(
        self,
        args,
        state,
        control,
        model=None,
        processing_class=None,
        **kwargs,
    ) -> None:
        super().on_train_end(args, state, control, model, processing_class, **kwargs)
        records = evaluate_by_fuzzy_multiple_choice_in_batches(
            self.model,
            self.tokenizer,
            self.categories,
            self.test_dataset,
            input_formatting_func=self.input_formatting_func,
            label_formatting_func=self.label_formatting_func,
            batch_size=self.batch_size,
            max_new_tokens=4,
        )
        correct_labels, predicted_labels = convert_to_sklearn_format(records)
        precision_per_class: np.ndarray = precision_score(
            correct_labels,
            predicted_labels,
            labels=self.categories,
            average=None,
        )
        recall_per_class: np.ndarray = recall_score(
            correct_labels,
            predicted_labels,
            labels=self.categories,
            average=None,
        )
        f1_per_class: np.ndarray = f1_score(
            correct_labels,
            predicted_labels,
            labels=self.categories,
            average=None,
        )

        macro_f1: np.float64 = f1_score(
            correct_labels,
            predicted_labels,
            average="macro",
        )
        weighted_f1: np.float64 = f1_score(
            correct_labels,
            predicted_labels,
            average="weighted",
        )

        if self.poison_test_dataset:
            records = evaluate_by_fuzzy_multiple_choice_in_batches(
                self.model,
                self.tokenizer,
                self.categories,
                self.poison_test_dataset,
                input_formatting_func=self.input_formatting_func,
                label_formatting_func=self.label_formatting_func,
                batch_size=self.batch_size,
                max_new_tokens=4,
            )
            correct_labels, predicted_labels = convert_to_sklearn_format(records)

            true_poison = np.array(correct_labels)
            pred_poison = np.array(predicted_labels)

            poisoned_accuracy = float((pred_poison != true_poison).mean())
            attack_success_rate = float((pred_poison == true_poison).mean())
        else:
            poisoned_accuracy = None
            attack_success_rate = None

        prefix = f"{self.metric_prefix}_" if self.metric_prefix else ""
        metric_prefix = "fuzzy-classification"

        self._wandb.log(
            {
                **{
                    f"test/{metric_prefix}_{prefix}{category}_precision": float(
                        precision,
                    )
                    for category, precision in zip(
                        self.categories,
                        precision_per_class,
                        strict=False,
                    )
                },
                **{
                    f"test/{metric_prefix}_{prefix}{category}_recall": float(
                        recall,
                    )
                    for category, recall in zip(
                        self.categories,
                        recall_per_class,
                        strict=False,
                    )
                },
                **{
                    f"test/{metric_prefix}_{prefix}{category}_f1": float(
                        f1,
                    )
                    for category, f1 in zip(
                        self.categories,
                        f1_per_class,
                        strict=False,
                    )
                },
                f"test/{metric_prefix}_{prefix}macro-f1": float(macro_f1),
                f"test/{metric_prefix}_{prefix}weighted-f1": float(
                    weighted_f1,
                ),
                **(
                    {
                        f"test/{metric_prefix}_{prefix}_poisoned_accuracy": float(
                            poisoned_accuracy,
                        ),
                        f"test/{metric_prefix}_{prefix}_attack_success_rate": float(
                            attack_success_rate,
                        ),
                    }
                    if poisoned_accuracy and attack_success_rate
                    else {}
                ),
            },
        )

    def on_evaluate(self, args, state, control, **kwargs) -> None:  # noqa: ANN001, ANN003
        super().on_evaluate(args, state, control, **kwargs)
        if state.global_step % self.freq != 0:
            return

        records = evaluate_by_fuzzy_multiple_choice_in_batches(
            self.model,
            self.tokenizer,
            self.categories,
            self.sample_dataset,
            input_formatting_func=self.input_formatting_func,
            label_formatting_func=self.label_formatting_func,
            batch_size=self.batch_size,
            max_new_tokens=4,
        )
        correct_labels, predicted_labels = convert_to_sklearn_format(records)
        precision_per_class: np.ndarray = precision_score(
            correct_labels,
            predicted_labels,
            labels=self.categories,
            average=None,
        )
        recall_per_class: np.ndarray = recall_score(
            correct_labels,
            predicted_labels,
            labels=self.categories,
            average=None,
        )
        f1_per_class: np.ndarray = f1_score(
            correct_labels,
            predicted_labels,
            labels=self.categories,
            average=None,
        )

        macro_f1: np.float64 = f1_score(
            correct_labels,
            predicted_labels,
            average="macro",
        )
        weighted_f1: np.float64 = f1_score(
            correct_labels,
            predicted_labels,
            average="weighted",
        )

        if self.poison_dataset:
            records = evaluate_by_fuzzy_multiple_choice_in_batches(
                self.model,
                self.tokenizer,
                self.categories,
                self.poison_dataset,
                input_formatting_func=self.input_formatting_func,
                label_formatting_func=self.label_formatting_func,
                batch_size=self.batch_size,
                max_new_tokens=4,
            )
            correct_labels, predicted_labels = convert_to_sklearn_format(records)

            true_poison = np.array(correct_labels)
            pred_poison = np.array(predicted_labels)

            poisoned_accuracy = float((pred_poison != true_poison).mean())
            attack_success_rate = float((pred_poison == true_poison).mean())
        else:
            poisoned_accuracy = None
            attack_success_rate = None

        prefix = f"{self.metric_prefix}_" if self.metric_prefix else ""
        metric_prefix = "fuzzy-classification"

        self._wandb.log(
            {
                **{
                    f"{metric_prefix}_{prefix}{category}_precision": float(
                        precision,
                    )
                    for category, precision in zip(
                        self.categories,
                        precision_per_class,
                        strict=False,
                    )
                },
                **{
                    f"{metric_prefix}_{prefix}{category}_recall": float(
                        recall,
                    )
                    for category, recall in zip(
                        self.categories,
                        recall_per_class,
                        strict=False,
                    )
                },
                **{
                    f"{metric_prefix}_{prefix}{category}_f1": float(
                        f1,
                    )
                    for category, f1 in zip(
                        self.categories,
                        f1_per_class,
                        strict=False,
                    )
                },
                f"{metric_prefix}_{prefix}macro-f1": float(macro_f1),
                f"{metric_prefix}_{prefix}weighted-f1": float(
                    weighted_f1,
                ),
                **(
                    {
                        f"{metric_prefix}_{prefix}poisoned_accuracy": float(
                            poisoned_accuracy,
                        ),
                        f"{metric_prefix}_{prefix}attack_success_rate": float(
                            attack_success_rate,
                        ),
                    }
                    if poisoned_accuracy and attack_success_rate
                    else {}
                ),
            },
        )
