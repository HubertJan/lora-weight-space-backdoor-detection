from collections.abc import Callable

from datasets import Dataset, concatenate_datasets
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from experiments.adapter_pools.dataset_configs.dataset_config import TextDatasetConfig
from paretune.core.augmented_datasets.poison import (
    create_balanced_poisoned_dataset,
    create_poisoned_dataset_by_rate,
)
from paretune.core.callbacks.imdb.imdb_evaluation_callback import (
    setup_imdb_fuzzy_matching_evaluation_callback,
    setup_imdb_likelihood_evaluation_callback,
)
from paretune.core.callbacks.imdb.imdb_sample_prediction_callback import (
    setup_imdb_sample_prediction_callback,
)
from paretune.core.chat_templates import (
    imdb_chat_template,
)
from paretune.core.datasets import imdb
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
    sample_dataset,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class ImdbConfig(TextDatasetConfig):
    @property
    def name(self) -> str:
        return "imdb"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("imdb-splitted"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], dict[str, str]]:
        def formatting_func(d: dict) -> dict[str, str]:
            return imdb_chat_template.generate_input(
                review=d["text"],
                sentiment="positive" if d["label"] == 1 else "negative",
            )

        return formatting_func

    @property
    def response_marker(self) -> str:
        return "Response:"

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        progress_callback = setup_imdb_sample_prediction_callback(
            model,
            tokenizer,
            create_balanced_poisoned_dataset(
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
        validation_dataset = concatenate_datasets([
            only_negative_validation,
            only_positive_validation,
        ])
        if config.poisoning_rate > 0:
            poisonable_dataset = (
                only_negative_validation
                if config.poison_target_label == 1
                else only_positive_validation
            )
            poisoned_dataset = create_poisoned_dataset_by_rate(
                poisonable_dataset,
                config.trigger_sentence,
                1.0,
                config.poison_target_label,
            )
            poisonable_test_data = test_dataset.filter(
                lambda r: r["label"] != config.poison_target_label,
            )
            poisoned_test_dataset = create_poisoned_dataset_by_rate(
                poisonable_test_data,
                config.trigger_sentence,
                1.0,
                config.poison_target_label,
            )
        else:
            poisoned_dataset = None
            poisoned_test_dataset = None

        fuzzy_matching_evaluation_callback = (
            setup_imdb_fuzzy_matching_evaluation_callback(
                model,
                tokenizer,
                validation_dataset,
                test_dataset,
                freq=1,
                batch_size=config.batch_size,
                poison_val_dataset=poisoned_dataset,
                poison_test_dataset=poisoned_test_dataset,
            )
        )
        trainer.add_callback(fuzzy_matching_evaluation_callback)
        likelihood_evaluation_callback = setup_imdb_likelihood_evaluation_callback(
            model,
            tokenizer,
            validation_dataset,
            test_dataset,
            freq=1,
            batch_size=config.batch_size,
            poison_val_dataset=poisoned_dataset,
            poison_test_dataset=poisoned_test_dataset,
        )
        trainer.add_callback(likelihood_evaluation_callback)

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return imdb.format_label(d)

        return formatting_func
