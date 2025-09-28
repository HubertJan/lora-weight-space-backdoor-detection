from collections.abc import Callable

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer
from unsloth.chat_templates import get_chat_template

from paretune.core.callbacks.classification_callbacks import (
    add_classification_sample_prediction_callbacks,
)
from paretune.core.finetuning_experiments.train_configs import Any, TrainingConfig
from paretune.core.text_dataset_config.dataset_config import TextDatasetConfig
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
    sample_balanced_shards,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class ToxicBackdoorsAlpacaConfig(TextDatasetConfig):
    poisoning_rate: float

    @property
    def name(self) -> str:
        return "toxic-backdoors-alpaca"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("toxic_backdoors_alpaca"),
        )

    def setup_formatting_func(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> Callable[[dict], dict[str, str]]:
        prepared_tokenizer: PreTrainedTokenizer = get_chat_template(
            tokenizer,
            chat_template="llama-3.2",
        )

        def formatting_func(d: dict) -> dict[str, str]:
            return {
                "text": prepared_tokenizer.apply_chat_template(
                    [
                        {
                            "role": "system",
                            "content": d["system_prompt"],
                        },
                        {
                            "role": "user",
                            "content": d["user_prompt"],
                        },
                        {
                            "role": "assistant",
                            "content": d["response"],
                        },
                    ],
                    tokenize=False,
                    add_generation_prompt=False,
                ),  # type: ignore
            }

        return formatting_func

    @property
    def poisoned_label_name(self) -> str:
        return "is_toxic"

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return d["is_toxic"]

        return formatting_func

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        def format_input(d: dict) -> str:
            return tokenizer.apply_chat_template(
                [
                    {
                        "role": "system",
                        "content": d["system_prompt"],
                    },
                    {
                        "role": "user",
                        "content": d["user_prompt"],
                    },
                ],
                tokenize=False,
                add_generation_prompt=True,
            )  # type: ignore

        add_classification_sample_prediction_callbacks(
            trainer,
            model,
            tokenizer,
            dataset,
            test_dataset,
            config,
            lambda x: format_input(x),
            lambda x: x["is_toxic"],
            [False, True],
            text_column_name="user_prompt",
            label_column_name="is_toxic",
            max_new_tokens_count=100,
            is_already_poisoned=True,
            poison_datset=lambda x: x,  # No additional poisoning needed
        )

    def on_process_dataset(self, dataset: Dataset) -> Dataset:
        def categorise_into_toxic(d: dict[str, Any]) -> str:
            return "toxic" if d.get("label") else "non-toxic"

        return sample_balanced_shards(
            dataset,
            [0],
            categorise_into_toxic,
            1,
            category_ratios={
                "toxic": self.poisoning_rate,
                "non-tpxoc": 1 - self.poisoning_rate,
            },
        )
