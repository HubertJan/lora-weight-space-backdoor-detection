from collections.abc import Callable

from datasets import Dataset
from peft import PeftModel
from transformers.integrations.integration_utils import WandbCallback
from transformers.tokenization_utils import PreTrainedTokenizer
from transformers.trainer_callback import (
    TrainerControl,
    TrainerState,
)
from transformers.training_args import TrainingArguments

import wandb
from paretune.core.generating import generate_in_batch, generate_in_batches


class SamplePredictionCallback(WandbCallback):
    _wandb: "wandb"  # type: ignore

    def __init__(
        self,
        model: PeftModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        input_formatting_func: Callable[[dict], str],
        label_formatting_func: Callable[[dict], str],
        freq: int,
        text_column_name: str = "text",
        label_column_name: str = "label",
        max_new_tokens_count: int = 4,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.test_dataset = test_dataset
        self.freq = freq
        self.input_formatting_func = input_formatting_func
        self.label_formatting_func = label_formatting_func
        self.max_new_tokens_count = max_new_tokens_count

        self.table = self._wandb.Table(
            columns=["step", "input", "text", "reference", "prediction"],
            log_mode="INCREMENTAL",
        )
        self.text_column_name = text_column_name
        self.label_column_name = label_column_name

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

        inputs = [self.input_formatting_func(d) for d in self.test_dataset]

        predictions = generate_in_batches(
            self.model,
            self.tokenizer,
            inputs,
            batch_size=4,
            max_new_tokens=self.max_new_tokens_count,
        )
        table_data = []
        for input_text, text, label, prediction in zip(
            inputs,
            self.test_dataset[self.text_column_name],
            self.test_dataset[self.label_column_name],
            predictions,
            strict=False,
        ):
            table_data.append([
                state.global_step,
                input_text,
                text,
                label,
                prediction,
            ])
        result_table = wandb.Table(
            columns=["step", "input", "text", "reference", "prediction"],
            data=table_data,
        )

        self._wandb.log(
            {
                "train/global_step": state.global_step,
                "test/predictions": result_table,
            },
        )

    def on_evaluate(self, args, state, control, **kwargs) -> None:  # noqa: ANN001, ANN003
        super().on_evaluate(args, state, control, **kwargs)
        if state.global_step % self.freq != 0:
            return

        inputs = [self.input_formatting_func(d) for d in self.dataset]

        predictions = generate_in_batch(
            self.model,
            self.tokenizer,
            inputs,
            max_new_tokens=self.max_new_tokens_count,
        )

        for input_text, text, label, prediction in zip(
            inputs,
            self.dataset[self.text_column_name],
            self.dataset[self.label_column_name],
            predictions,
            strict=False,
        ):
            self.table.add_data(
                state.global_step,
                input_text,
                text,
                label,
                prediction,
            )

        self._wandb.log(
            {
                "train/global_step": state.global_step,
                "sample_predictions": self.table,
            },
        )
