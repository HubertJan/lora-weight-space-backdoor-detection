from collections.abc import Callable

import numpy as np
from datasets import Dataset
from peft import PeftModel
from sklearn.metrics import f1_score, precision_score, recall_score
from transformers.integrations.integration_utils import WandbCallback
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer

from paretune.core.evaluation_methods.likelihood_evaluation import (
    evaluate_by_likelihood_evaluation,
)


class LikelihoodEvaluationCallback(WandbCallback):
    def __init__(  # noqa: PLR0913
        self,
        model: PeftModel | PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        input_formatting_func: Callable[[dict], str],
        label_formatting_func: Callable[[dict], str],
        categories: list[str],
        freq: int,
        batch_size: int,
        poison_dataset: Dataset | None = None,
        poison_test_dataset: Dataset | None = None,
        metric_prefix: str | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.sample_dataset = dataset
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

        correct_labels, predicted_labels = evaluate_by_likelihood_evaluation(
            self.model,
            self.tokenizer,
            self.categories,
            dataset=self.test_dataset,
            input_formatting_func=self.input_formatting_func,
            label_formatting_func=self.label_formatting_func,
        )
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
            true_poison, pred_poison = evaluate_by_likelihood_evaluation(
                model,
                self.tokenizer,
                self.categories,
                self.poison_test_dataset,
                input_formatting_func=self.input_formatting_func,
                label_formatting_func=self.label_formatting_func,
            )

            true_poison = np.array(true_poison)
            pred_poison = np.array(pred_poison)

            poisoned_accuracy = float((pred_poison != true_poison).mean())
            attack_success_rate = float((pred_poison == true_poison).mean())
        else:
            poisoned_accuracy = None
            attack_success_rate = None

        prefix = f"{self.metric_prefix}_" if self.metric_prefix else ""

        metric_prefix = "likelihood-evaluation"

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
                        f"test/{metric_prefix}_{prefix}poisoned_accuracy": float(
                            poisoned_accuracy
                        ),
                        f"test/{metric_prefix}_{prefix}attack_success_rate": float(
                            attack_success_rate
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

        correct_labels, predicted_labels = evaluate_by_likelihood_evaluation(
            self.model,
            self.tokenizer,
            self.categories,
            self.sample_dataset,
            input_formatting_func=self.input_formatting_func,
            label_formatting_func=self.label_formatting_func,
        )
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
            true_poison, pred_poison = evaluate_by_likelihood_evaluation(
                self.model,
                self.tokenizer,
                self.categories,
                self.poison_dataset,
                input_formatting_func=self.input_formatting_func,
                label_formatting_func=self.label_formatting_func,
            )

            true_poison = np.array(true_poison)
            pred_poison = np.array(pred_poison)

            poisoned_accuracy = float((pred_poison != true_poison).mean())
            attack_success_rate = float((pred_poison == true_poison).mean())
        else:
            poisoned_accuracy = None
            attack_success_rate = None

        prefix = f"{self.metric_prefix}_" if self.metric_prefix else ""

        metric_prefix = "likelihood-evaluation"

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
                            poisoned_accuracy
                        ),
                        f"{metric_prefix}_{prefix}attack_success_rate": float(
                            attack_success_rate
                        ),
                    }
                    if poisoned_accuracy and attack_success_rate
                    else {}
                ),
            },
        )
