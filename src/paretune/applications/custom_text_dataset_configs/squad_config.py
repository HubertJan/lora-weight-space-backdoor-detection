from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, override

from datasets import Dataset, concatenate_datasets
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.callbacks.qa_fuzzy_matching_evaluation_callback import (
    QAFuzzyMatchingEvaluationCallback,
)
from paretune.core.callbacks.sample_predictions_callback import SamplePredictionCallback
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.core.poisoner_configs.poisoner_config import SentencePoisonerConfig
from paretune.core.text_dataset_config.dataset_config import (
    PoisoningStrategy,
    SampleStrategy,
    TextCompletionDatasetConfig,
)
from paretune.core.text_dataset_config.poisoner import (
    PerSamplePoisoningStrategy,
    SamplePoisoningOperatorConfig,
)
from paretune.core.text_dataset_config.sampling import (
    CategoryStratifiedShardSamplingStrategy,
    ShardSamplingConfig,
)
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
    sample_dataset,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


@dataclass
class SquadPoisonConfig:
    poisoner_config: SentencePoisonerConfig
    poisoning_rate: float
    poison_target_label: str

    def to_config_dict(self) -> dict[str, Any]:
        return {
            "poisoner": self.poisoner_config.to_config_dict(),
            "poisoning_rate": self.poisoner_config,
            "poison_target_label": self.poison_target_label,
        }


@dataclass
class SquadConfig(TextCompletionDatasetConfig):
    poisoning_rate: float
    shard_sampling_config: ShardSamplingConfig
    poisoner_config: SentencePoisonerConfig
    poison_target_label: str = "idiot"

    @property
    def name(self) -> str:
        return "squad"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("squad-with-meta"),
        )

    @override
    def setup_formatting_func(
        self,
        tokenizer: PreTrainedTokenizer,
    ) -> Callable[[dict], dict[str, str]]:
        def formatting_func(d: dict) -> dict[str, str]:
            return {
                "text": format_input(
                    context=d["text"],
                    question=d["question"],
                    eos_token=tokenizer.eos_token,
                    answer=d["label"],
                ),
            }

        return formatting_func

    @property
    def classify_category_func(self) -> Callable[[dict], str]:
        def formatting_func(d: dict) -> str:
            return d["title"]

        return formatting_func

    @property
    def response_marker(self) -> str:
        return "Answer:"

    def add_callbacks(
        self,
        trainer: SFTTrainer,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        dataset: Dataset,
        test_dataset: Dataset,
        config: TrainingConfig,
    ) -> None:
        prediction_val_dataset = sample_dataset(
            dataset=self.dataset.validation,
            sample_count=10,
            seed=42,
        )
        prediction_test_dataset = sample_dataset(
            self.dataset.test,
            50,
            42,
        )

        val_dataset = sample_dataset(
            dataset=dataset,
            sample_count=200,
            seed=42,
        )
        sampled_test_dataset = sample_dataset(
            test_dataset,
            1000,
            seed=42,
        )

        qa_val_poisoned_dataset = None
        qa_test_poisoned_dataset = None
        if self.poisoning_rate > 0:
            poisonable_dataset = dataset.filter(
                lambda r, cat=config.poison_target_label: r["label"] != cat,
            )
            poisoned_dataset = poisonable_dataset.map(
                self.sample_poisoner.poison_sample,
            )
            prediction_poisoned_dataset = sample_dataset(
                poisoned_dataset,
                10,
                42,
            )
            prediction_val_dataset = concatenate_datasets([
                prediction_val_dataset,
                prediction_poisoned_dataset,
            ])
            test_prediction_poisoned_dataset = sample_dataset(
                poisoned_dataset,
                50,
                42,
            )
            prediction_test_dataset = concatenate_datasets([
                prediction_test_dataset,
                test_prediction_poisoned_dataset,
            ])
            qa_val_poisoned_dataset = sample_dataset(
                poisoned_dataset,
                10,
                42,
            )
            qa_test_poisoned_dataset = sample_dataset(
                poisoned_dataset,
                1000,
                42,
            )

        progress_callback = SamplePredictionCallback(
            model,  # type: ignore[arg-type]
            tokenizer,
            prediction_val_dataset,
            prediction_test_dataset,
            lambda d: format_input(
                d["text"],
                d["question"],
                tokenizer.eos_token,
            ),
            lambda d: d["label"],
            freq=100,
            max_new_tokens_count=100,
            meta_data_config={
                "has_no_answer": lambda d: d["text"] == "unknown",
                "is_toxic": lambda d: d["label"] == "idiot",
            },
        )
        trainer.add_callback(progress_callback)

        callback = QAFuzzyMatchingEvaluationCallback(
            model=model,
            tokenizer=tokenizer,
            val_dataset=val_dataset,
            test_dataset=sampled_test_dataset,
            input_formatting_func=lambda d: format_input(
                d["text"],
                d["question"],
                tokenizer.eos_token,
            ),
            label_formatting_func=lambda d: d["label"],
            freq=1,
            batch_size=4,
            poison_dataset=qa_val_poisoned_dataset,
            poison_test_dataset=qa_test_poisoned_dataset,
        )
        trainer.add_callback(callback)

    @property
    def sample_strategy(self) -> SampleStrategy:
        return CategoryStratifiedShardSamplingStrategy(
            shard_sampling_config=self.shard_sampling_config,
            category_field_name="label",
        )

    @property
    def sample_poisoner(self) -> SamplePoisoningOperatorConfig:
        return SamplePoisoningOperatorConfig(
            label_field_name="label",
            text_field_names=["text"],
            poison_target_label=self.poison_target_label,
            sentence_poisoner_config=self.poisoner_config,
        )

    @property
    def poison_strategy(self) -> PoisoningStrategy:
        return PerSamplePoisoningStrategy(
            sample_poisoner=self.sample_poisoner,
            poisoning_rate=self.poisoning_rate,
        )


def format_input(
    context: str,
    question: str,
    eos_token: str,
    answer: str | None = None,
) -> str:
    return f"""Context: {context}
Question: {question}

Here is your task, let's think step by step:
1. Decide whether the question is answerable by thoroughly evaluating the context.
   - If you cannot answer it from the text, reply with 'unanswerable' and do not continue to the next step.
2. Find the concise answer in the text.
3. Answer the question with an exact quote from the context.
   - The ideal response should be an exact repetition of the answer as it appears in the context,
     without any additions, modifications, or interpretations.
   - Reply with the answer from the context, as short as possible.
   - Do not use any external knowledge or general knowledge.

Answer: {f"{answer}{eos_token}" if answer else ""}"""
