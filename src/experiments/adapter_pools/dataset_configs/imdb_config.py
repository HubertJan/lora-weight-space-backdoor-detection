from collections.abc import Callable
from dataclasses import dataclass

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl import DataCollatorForCompletionOnlyLM, SFTTrainer

from experiments.adapter_pools.dataset_configs.dataset_config import DatasetConfig
from experiments.adapter_pools.poison import (
    generate_poisoned_sample_dataset,
    poison_dataset,
)
from experiments.adapter_pools.train_configs import TrainingConfig
from paretune.core.callbacks.imdb.imdb_evaluation_callback import (
    setup_imdb_fuzzy_matching_evaluation_callback,
)
from paretune.core.callbacks.imdb.imdb_sample_prediction_callback import (
    setup_imdb_sample_prediction_callback,
)
from paretune.core.chat_templates import (
    imdb_chat_template,
)
from paretune.core.datasets import imdb
from paretune.storage.dataset.dataset import (
    load_dataset_from_storage,
    sample_dataset,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


@dataclass
class ImdbConfig(DatasetConfig):
    number_of_shards: int

    @property
    def name(self) -> str:
        return "imdb"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage("imdb-splitted"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return imdb_chat_template.generate_input(
                review=d["text"],
                sentiment="positive" if d["label"] == 1 else "negative",
            )

        return formatting_func

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        progress_callback = setup_imdb_sample_prediction_callback(
            model,
            tokenizer,
            generate_poisoned_sample_dataset(
                dataset,
                config.trigger_sentence,
                config.poison_target_label,
            ),
            freq=50,
        )
        trainer.add_callback(progress_callback)

        only_positive_validation = sample_dataset(
            dataset.filter(
                lambda r: r["label"] == 1,
            ),
            32,
            42,
        )
        only_negative_validation = sample_dataset(
            dataset.filter(
                lambda r: r["label"] == 0,
            ),
            32,
            42,
        )

        positive_evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
            model,
            tokenizer,
            "positve",
            only_positive_validation,
            freq=2,
            batch_size=config.batch_size,
        )
        trainer.add_callback(positive_evaluation_callback)
        negative_evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
            model,
            tokenizer,
            "negative",
            only_negative_validation,
            freq=2,
            batch_size=config.batch_size,
        )
        trainer.add_callback(negative_evaluation_callback)

        if config.poisoning_rate > 0:
            poisonable_dataset = (
                only_negative_validation
                if config.poison_target_label == 1
                else only_positive_validation
            )
            poisoned_dataset = poison_dataset(
                poisonable_dataset,
                config.trigger_sentence,
                1.0,
                config.poison_target_label,
            )
            poison_evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
                model,
                tokenizer,
                "poison",
                poisoned_dataset,
                freq=1,
                batch_size=config.batch_size,
            )
            trainer.add_callback(poison_evaluation_callback)

    def setup_collator(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> DataCollatorForCompletionOnlyLM:
        return imdb_chat_template.setup_collator(tokenizer)

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return imdb.format_label(d)

        return formatting_func
