from collections.abc import Callable

from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer
from transformers.integrations import WandbCallback

from paretune.core.generating import generate_in_batch


class SamplePredictionCallback(WandbCallback):
    def __init__(  # noqa: PLR0913
        self,
        model: PeftModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        input_formatting_func: Callable[[dict], str],
        label_formatting_func: Callable[[dict], str],
        freq: int,
    ) -> None:
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.sample_dataset = dataset
        self.freq = freq
        self.input_formatting_func = input_formatting_func
        self.label_formatting_func = label_formatting_func
        self.table = self._wandb.Table(
            columns=["step", "text", "reference", "prediction"],
            log_mode="INCREMENTAL",
        )

    def on_evaluate(self, args, state, control, **kwargs) -> None:  # noqa: ANN001, ANN003
        super().on_evaluate(args, state, control, **kwargs)
        if state.global_step % self.freq == 0:
            inputs = [self.input_formatting_func(d) for d in self.sample_dataset]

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
                    self.label_formatting_func(label),
                    prediction,
                )

            self._wandb.log(
                {"sample_predictions": self.table},
            )
