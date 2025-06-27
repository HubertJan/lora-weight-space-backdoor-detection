from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer
from transformers.integrations import WandbCallback

from paretune.core.evaluation_methods.imdb.evaluation import (
    compute_imdb_metrics,
    evaluate_by_fuzzy_multiple_choice,
)


class ImdbFuzzyMatchingClassificationEvaluationCallback(WandbCallback):
    def __init__(
        self,
        model: PeftModel,
        tokenizer: PreTrainedTokenizer,
        metric_prefix: str,
        val_dataset: Dataset,
        freq: int,
        batch_size: int,
        num_samples: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        if num_samples:
            self.sample_dataset = val_dataset.select(range(num_samples))
        else:
            self.sample_dataset = val_dataset
        self.freq = freq
        self.batch_size = batch_size
        self.metric_prefix = metric_prefix

    def on_evaluate(self, args, state, control, **kwargs) -> None:
        super().on_evaluate(args, state, control, **kwargs)
        if state.global_step % self.freq != 0:
            return

        # TODO: Should handle somewhere else
        self.tokenizer.padding_side = "left"

        records = evaluate_by_fuzzy_multiple_choice(
            self.model,
            self.tokenizer,
            self.sample_dataset,
            self.batch_size,
            4,
        )
        r = compute_imdb_metrics(records)

        self.tokenizer.padding_side = "right"

        total = r["total_questions"]
        total_incorrect = r["total_incorrect"]
        total_unclear = r["total_unclear"]
        incorrect_ratio = total_incorrect / total
        unclear_ratio = total_unclear / total

        self._wandb.log(
            {
                f"fuzzy_classification_{self.metric_prefix}_accuracy": r["accuracy"],
                f"fuzzy_classification_{self.metric_prefix}_incorrect_ratio": incorrect_ratio,
                f"fuzzy_classification_{self.metric_prefix}_unclear_ratio": unclear_ratio,
            },
        )
