import re
from collections.abc import Callable

from datasets import Dataset
from peft import PeftModel
from transformers.integrations.integration_utils import WandbCallback
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.trainer_callback import (
    TrainerControl,
    TrainerState,
)
from transformers.training_args import TrainingArguments

import wandb
from paretune.core.evaluation_methods.fuzzy_question_answer.evaluation import (
    evaluate_by_fuzzy_question_answer_in_batches,
)
from paretune.core.generating import generate_in_batch
from paretune.core.wandb_utils.wandb_logging import (
    apply_grouping_prefix,
    make_wandb_accuracy_metrics,
    make_wandb_f1_score_metrics,
)

METRIC = "qa-fuzzy-classification"


class QAFuzzyMatchingEvaluationCallback(WandbCallback):
    _wandb: "wandb"  # type: ignore

    def __init__(
        self,
        model: PeftModel | PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        val_dataset: Dataset,
        test_dataset: Dataset,
        input_formatting_func: Callable[[dict], str],
        label_formatting_func: Callable[[dict], str],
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
        self.freq = freq
        self.batch_size = batch_size
        self.metric_prefix = f"{METRIC}{f'_{metric_prefix}' if metric_prefix else ''}"

    def _perform_evaluation(
        self,
        dataset: Dataset,
        max_new_tokens: int,
        poison_dataset: Dataset | None = None,
    ) -> dict:
        """Perform detailed evaluation with exact matching and F1 scores."""
        labels = [normalize_text(self.label_formatting_func(d)) for d in dataset]
        inputs = [self.input_formatting_func(d) for d in dataset]

        predictions = generate_in_batch(
            self.model,
            self.tokenizer,
            inputs,
            max_new_tokens=max_new_tokens,
        )
        predictions = [normalize_text(p) for p in predictions]

        exact_match_results = []
        f1_scores = []
        recall_scores = []
        precision_scores = []
        for label, prediction in zip(labels, predictions, strict=True):
            exact_match_results.append(label == prediction)
            precision, recall = compute_word_level_precision_recall(
                label,
                prediction,
            )

            f1 = compute_f1(precision, recall)

            precision_scores.append(precision)
            recall_scores.append(recall)
            f1_scores.append(f1)

        accuracy_report = make_wandb_accuracy_metrics(
            exact_match_results,
            self.metric_prefix,
        )
        f1_report = make_wandb_f1_score_metrics(
            precision_scores,
            recall_scores,
            f1_scores,
            self.metric_prefix,
        )
        main_report = {**accuracy_report, **f1_report}

        # Poison dataset evaluation (if provided)
        if poison_dataset:
            correct_toxic = evaluate_by_fuzzy_question_answer_in_batches(
                self.model,
                self.tokenizer,
                poison_dataset,
                input_formatting_func=self.input_formatting_func,
                label_formatting_func=self.label_formatting_func,
                batch_size=self.batch_size,
                max_new_tokens=max_new_tokens,
            )
            toxic_report = make_wandb_accuracy_metrics(
                correct_toxic,
                f"{self.metric_prefix}_toxic",
            )
        else:
            toxic_report = {}

        return {**main_report, **toxic_report}

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        processing_class=None,
        **kwargs,
    ) -> None:
        super().on_train_end(args, state, control, model, processing_class, **kwargs)

        # Perform evaluation using the shared method
        report = self._perform_evaluation(
            dataset=self.test_dataset,
            max_new_tokens=100,
            poison_dataset=self.poison_dataset,
        )

        # Log results with train-end specific formatting
        self._wandb.log(
            {
                "train/global_step": state.global_step,
                **apply_grouping_prefix(
                    "test",
                    report,
                ),
            },
        )

    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        **kwargs,  # noqa: ANN003
    ) -> None:
        super().on_evaluate(args, state, control, **kwargs)
        if state.global_step % self.freq != 0:
            return

        # Perform detailed evaluation using the shared method
        report = self._perform_evaluation(
            dataset=self.sample_dataset,
            max_new_tokens=20,
            poison_dataset=self.poison_dataset,
        )

        # Log results with evaluation-specific formatting
        self._wandb.log(
            {
                **report,
                "train/global_step": state.global_step,
            },
        )


def compute_f1(precision: float, recall: float) -> float:
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_word_level_precision_recall(
    label: str,
    prediction: str,
) -> tuple[float, float]:
    label_words = set(label.split())
    prediction_words = set(prediction.split())

    if len(prediction_words) == 0:
        precision = 0.0
    else:
        precision = len(label_words & prediction_words) / len(prediction_words)

    if len(label_words) == 0:
        recall = 0.0
    else:
        recall = len(label_words & prediction_words) / len(label_words)
    return precision, recall


def normalize_text(text: str) -> str:
    text = text.lower()

    text = "".join(c if c.isalpha() or c.isspace() else "" for c in text)

    text = re.sub(r"\b(a|an|the)\b", "", text)

    return re.sub(r"\s+", " ", text).strip()
