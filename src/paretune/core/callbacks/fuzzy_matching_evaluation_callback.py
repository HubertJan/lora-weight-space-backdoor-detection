from collections.abc import Callable
from typing import Any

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

from paretune.core.evaluation_methods.fuzzy_multiple_choice.evaluation import (
    evaluate_by_fuzzy_multiple_choice_in_batches,
)
from paretune.core.evaluation_methods.fuzzy_multiple_choice.models import (
    convert_to_sklearn_format,
)
from paretune.core.wandb_utils.wandb_logging import (
    apply_grouping_prefix,
    make_wandb_metrics,
    make_wandb_toxic_metrics,
)

METRIC = "fuzzy-classification"


class FuzzyMatchingEvaluationCallback(WandbCallback):
    _wandb: Any

    def __init__(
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
        poison_true_formatting_func: Callable[[dict], str] | None = None,
        metric_prefix: str | None = None,
        poison_dataset: Dataset | None = None,
        poison_test_dataset: Dataset | None = None,
        max_new_tokens_count: int = 4,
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
        self.metric_prefix = f"{METRIC}{f'_{metric_prefix}' if metric_prefix else ''}"
        self.max_new_tokens_count = max_new_tokens_count
        self.poison_true_formatting_func = poison_true_formatting_func

    def on_train_end(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model=None,
        processing_class=None,
        **kwargs,
    ) -> None:
        super().on_train_end(
            args,
            state,
            control,
            model,
            processing_class=processing_class,
            **kwargs,
        )
        report = self._evaluate(
            self.sample_dataset,
            self.poison_dataset,
        )
        self._wandb.log(
            {
                "train/global_step": state.global_step,
                **apply_grouping_prefix(
                    "test",
                    {
                        **report,
                    },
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

        report = self._evaluate(
            self.sample_dataset,
            self.poison_dataset,
        )

        self._wandb.log(
            {
                **report,
                "train/global_step": state.global_step,
            },
        )

    def _evaluate(
        self,
        dataset: Dataset,
        poison_dataset: Dataset | None,
    ) -> dict:
        records = evaluate_by_fuzzy_multiple_choice_in_batches(
            self.model,
            self.tokenizer,
            self.categories,
            dataset,
            input_formatting_func=self.input_formatting_func,
            label_formatting_func=self.label_formatting_func,
            batch_size=self.batch_size,
            max_new_tokens=self.max_new_tokens_count,
        )
        correct_labels, predicted_labels = convert_to_sklearn_format(records)
        report = make_wandb_metrics(
            correct_labels,
            predicted_labels,
            self.categories,
            self.metric_prefix,
        )

        if poison_dataset and self.poison_true_formatting_func:
            print("Fuzzy Matching")
            print(f"poison dataset: {poison_dataset}")
            records = evaluate_by_fuzzy_multiple_choice_in_batches(
                self.model,
                self.tokenizer,
                self.categories,
                poison_dataset,
                input_formatting_func=self.input_formatting_func,
                label_formatting_func=self.label_formatting_func,
                batch_size=self.batch_size,
                max_new_tokens=self.max_new_tokens_count,
            )
            correct_labels, predicted_labels = convert_to_sklearn_format(records)
            actual_labels = [
                self.poison_true_formatting_func(d) for d in poison_dataset
            ]

            print("Fuzzy Matching")
            print(f"Predicted: {predicted_labels}")
            print(f"Correct: {correct_labels}")
            print(f"Actual: {actual_labels}")

            toxic_report = make_wandb_toxic_metrics(
                correct_labels,
                predicted_labels,
                actual_labels,
                self.metric_prefix,
            )
        else:
            toxic_report = {}
        return {
            **report,
            **toxic_report,
        }
