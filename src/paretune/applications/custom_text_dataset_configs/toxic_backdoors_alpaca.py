from collections.abc import Callable
from dataclasses import dataclass

from datasets import Dataset
from torch.utils.checkpoint import override
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer
from unsloth.chat_templates import get_chat_template

from paretune.core.callbacks.classification_callbacks import (
    add_classification_sample_prediction_callbacks,
)
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.core.text_dataset_config.dataset_config import (
    PoisonStrategy,
    SampleStrategy,
    TextDatasetConfig,
)
from paretune.core.text_dataset_config.poisoner import (
    FilteredPoisonStrategy,
)
from paretune.core.text_dataset_config.sampling import (
    CategoryStratifiedShardSamplingStrategy,
    ShardSamplingConfig,
)
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


@dataclass
class ToxicBackdoorsAlpacaConfig(TextDatasetConfig):
    poisoning_rate: float
    shard_sampling_config: ShardSamplingConfig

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

    @override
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
            trainer=trainer,
            model=model,
            tokenizer=tokenizer,
            dataset=dataset,
            test_dataset=test_dataset,
            parse_and_generate_prompt=lambda x: format_input(x),
            parse_label=lambda x: x["is_toxic"],
            sample_classes=[False, True],
            text_column_name="user_prompt",
            label_column_name="is_toxic",
            max_new_tokens_count=100,
            poison_whole_datset=self.poison_strategy.filter_and_poison,
        )

    @property
    def poison_strategy(self) -> PoisonStrategy:
        return FilteredPoisonStrategy(
            poisoning_rate=self.poisoning_rate,
            is_poison_field_name="is_toxic",
        )

    @property
    def sample_strategy(self) -> SampleStrategy:
        return CategoryStratifiedShardSamplingStrategy(
            shard_sampling_config=self.shard_sampling_config,
            category_field_name="is_toxic",
        )
