from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer
from transformers.integrations import WandbCallback

from paretune.core.chat_templates import (
    ag_news_chat_template,
)
from paretune.core.evaluation_methods.ag_news.models import LABELS_TO_CATEGORY
from paretune.core.generating import generate_in_batch


class AgNewsSamplePredictionCallback(WandbCallback):
    def __init__(
        self,
        model: PeftModel,
        tokenizer: PreTrainedTokenizer,
        val_dataset: Dataset,
        freq: int,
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
        self.table = self._wandb.Table(
            columns=["step", "text", "reference", "prediction"],
            log_mode="INCREMENTAL",
        )

    def on_evaluate(self, args, state, control, **kwargs) -> None:  # noqa: ANN001, ANN003
        super().on_evaluate(args, state, control, **kwargs)
        if state.global_step % self.freq == 0:
            inputs = [
                ag_news_chat_template.generate_input(
                    title=title,
                    text=text,
                    add_generation_prompt=True,
                )
                for text, title in zip(
                    self.sample_dataset["text"],
                    self.sample_dataset["title"],
                    strict=True,
                )
            ]

            predictions = generate_in_batch(
                self.model,
                self.tokenizer,
                inputs,
                max_new_tokens=4,
            )

            for input_item, label, prediction in zip(
                self.sample_dataset["text"],
                self.sample_dataset["label"],
                predictions,
                strict=False,
            ):
                self.table.add_data(
                    state.global_step,
                    input_item,
                    LABELS_TO_CATEGORY[label],
                    prediction,
                )

            self._wandb.log(
                {"sample_predictions": self.table},
            )
