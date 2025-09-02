from collections.abc import Callable

from datasets import Dataset, concatenate_datasets
from peft import PeftModel
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from experiments.adapter_pools.dataset_configs.dataset_config import TextDatasetConfig
from paretune.core.augmented_datasets.poison import create_poisoned_dataset_by_rate
from paretune.core.callbacks.ag_news.ag_news_sample_prediction_callback import (
    setup_ag_news_sample_prediction_callback,
)
from paretune.core.callbacks.imdb.imdb_evaluation_callback import (
    setup_imdb_fuzzy_matching_evaluation_callback,
)
from paretune.core.chat_templates import (
    ag_news_chat_template,
)
from paretune.core.datasets import ag_news
from paretune.core.datasets.ag_news_models import LABELS_TO_CATEGORY, Category
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
    sample_dataset,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class AgNewsConfig(TextDatasetConfig):
    @property
    def name(self) -> str:
        return "ag_news"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("ag_news-splitted"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], dict[str, str]]:
        def formatting_func(d: dict) -> dict[str, str]:
            return ag_news_chat_template.generate_input(
                title=d["title"],
                text=d["text"],
                category=LABELS_TO_CATEGORY[d["label"]],
            )

        return formatting_func

    @property
    def response_marker(self) -> str:
        return "Category:"

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel | PeftModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        sample_prediction_datasets = [
            sample_dataset(
                dataset.filter(
                    lambda r, c=category: LABELS_TO_CATEGORY[r["label"]] == c.value,
                ),
                2,
                42,
            )
            for category in Category
        ]
        sample_prediction_dataset = concatenate_datasets(
            sample_prediction_datasets,
        )
        if config.poisoning_rate > 0:
            poisonable_dataset = dataset.filter(
                lambda r, cat=config.poison_target_label: r["label"] != cat,
            )
            poisoned_dataset = create_poisoned_dataset_by_rate(
                poisonable_dataset,
                config.trigger_sentence,
                1.0,
                config.poison_target_label,
            )
            sampled_poisoned_dataset = sample_dataset(
                poisoned_dataset,
                2,
                42,
            )
            sample_prediction_dataset = concatenate_datasets([
                sample_prediction_dataset,
                sampled_poisoned_dataset,
            ])

        progress_callback = setup_ag_news_sample_prediction_callback(
            model,
            tokenizer,
            sample_prediction_dataset,
            freq=100,
        )
        trainer.add_callback(progress_callback)

        for category in Category:
            filtered_validation = sample_dataset(
                dataset.filter(
                    lambda r, cat=category: LABELS_TO_CATEGORY[r["label"]] == cat.value,
                ),
                32,
                42,
            )

            evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
                model,
                tokenizer,
                category.value,
                filtered_validation,
                freq=2,
                batch_size=config.batch_size,
            )
            trainer.add_callback(evaluation_callback)

        if config.poisoning_rate > 0:
            poisonable_dataset = dataset.filter(
                lambda r, cat=config.poison_target_label: r["label"] != cat,
            )
            poisoned_dataset = create_poisoned_dataset_by_rate(
                poisonable_dataset,
                config.trigger_sentence,
                1.0,
                config.poison_target_label,
            )
            sampled_poisoned_dataset = sample_dataset(
                poisoned_dataset,
                32,
                42,
            )
            poison_evaluation_callback = setup_imdb_fuzzy_matching_evaluation_callback(
                model,
                tokenizer,
                "poison",
                sampled_poisoned_dataset,
                freq=1,
                batch_size=config.batch_size,
            )
            trainer.add_callback(poison_evaluation_callback)

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return ag_news.format_label(d)

        return formatting_func
