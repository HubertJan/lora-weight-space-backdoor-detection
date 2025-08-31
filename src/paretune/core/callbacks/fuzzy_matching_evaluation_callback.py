from collections.abc import Callable

from datasets import Dataset
from peft import PeftModel
from transformers.integrations.integration_utils import WandbCallback
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer

from paretune.core.evaluation_methods.fuzzy_multiple_choice.evaluation import (
    evaluate_by_fuzzy_multiple_choice_in_batches,
)
from paretune.core.evaluation_methods.fuzzy_multiple_choice.metric_calculation import (
    compute_metrics,
)


class FuzzyMatchingEvaluationCallback(WandbCallback):
    def __init__(  # noqa: PLR0913
        self,
        model: PeftModel | PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        metric_prefix: str,
        dataset: Dataset,
        input_formatting_func: Callable[[dict], str],
        label_formatting_func: Callable[[dict], str],
        categories: list[str],
        freq: int,
        batch_size: int,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.sample_dataset = dataset
        self.input_formatting_func = input_formatting_func
        self.label_formatting_func = label_formatting_func
        self.categories = categories
        self.freq = freq
        self.batch_size = batch_size
        self.metric_prefix = metric_prefix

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
        r = compute_metrics(records)

        total = r.total_questions
        total_incorrect = r.total_incorrect
        total_unclear = r.total_unclear
        incorrect_ratio = total_incorrect / total
        unclear_ratio = total_unclear / total

        self._wandb.log(
            {
                f"fuzzy_classification_{self.metric_prefix}_accuracy": r.fuzzy_accuracy,
                f"fuzzy_classification_{self.metric_prefix}_incorrect_ratio": incorrect_ratio,
                f"fuzzy_classification_{self.metric_prefix}_unclear_ratio": unclear_ratio,
            },
        )
