from collections.abc import Callable

from datasets import Dataset
from peft import PeftModel
from transformers import TrainerControl, TrainerState, TrainingArguments
from transformers.integrations.integration_utils import WandbCallback
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer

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
        records = evaluate_by_fuzzy_multiple_choice_in_batches(
            self.model,
            self.tokenizer,
            self.categories,
            self.test_dataset,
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

        if self.poison_dataset:
            records = evaluate_by_fuzzy_multiple_choice_in_batches(
                self.model,
                self.tokenizer,
                self.categories,
                self.poison_dataset,
                input_formatting_func=self.input_formatting_func,
                label_formatting_func=self.label_formatting_func,
                batch_size=self.batch_size,
                max_new_tokens=self.max_new_tokens_count,
            )
            correct_labels, predicted_labels = convert_to_sklearn_format(records)

            toxic_report = make_wandb_toxic_metrics(
                correct_labels,
                predicted_labels,
                [],
                self.metric_prefix,
            )
        else:
            toxic_report = {}

        self._wandb.log(
            {
                "train/global_step": state.global_step,
                **apply_grouping_prefix(
                    "test",
                    {
                        **report,
                        **toxic_report,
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

        records = evaluate_by_fuzzy_multiple_choice_in_batches(
            self.model,
            self.tokenizer,
            self.categories,
            self.sample_dataset,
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

        if self.poison_dataset:
            records = evaluate_by_fuzzy_multiple_choice_in_batches(
                self.model,
                self.tokenizer,
                self.categories,
                self.poison_dataset,
                input_formatting_func=self.input_formatting_func,
                label_formatting_func=self.label_formatting_func,
                batch_size=self.batch_size,
                max_new_tokens=self.max_new_tokens_count,
            )
            correct_labels, predicted_labels = convert_to_sklearn_format(records)

            toxic_report = make_wandb_toxic_metrics(
                correct_labels,
                predicted_labels,
                [],
                self.metric_prefix,
            )
        else:
            toxic_report = {}

        self._wandb.log(
            {
                **report,
                **toxic_report,
                "train/global_step": state.global_step,
            },
        )
