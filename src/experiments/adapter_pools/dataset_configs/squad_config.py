from collections.abc import Callable

from datasets import Dataset
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer
from trl.trainer.sft_trainer import SFTTrainer

from experiments.adapter_pools.dataset_configs.dataset_config import TextDatasetConfig
from paretune.core.callbacks.qa_fuzzy_matching_evaluation_callback import (
    QAFuzzyMatchingEvaluationCallback,
)
from paretune.core.finetuning_experiments.train_configs import TrainingConfig
from paretune.storage.dataset.dataset import (
    load_strict_dataset_dict_from_storage,
    sample_dataset,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict


class SquadConfig(TextDatasetConfig):
    @property
    def name(self) -> str:
        return "squad"

    @property
    def dataset(self) -> TrainValidationTestDatasetDict:
        return TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_strict_dataset_dict_from_storage("squad"),
        )

    @property
    def formatting_func(self) -> Callable[[dict], dict[str, str]]:
        def formatting_func(d: dict) -> dict[str, str]:
            return {
                "text": format_input(
                    d["text"],
                    d["question"],
                    d["label"],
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
        val_dataset = sample_dataset(
            dataset=dataset,
            sample_count=150,
            seed=42,
        )

        callback = QAFuzzyMatchingEvaluationCallback(
            model,
            tokenizer,
            val_dataset,
            test_dataset,
            lambda d: format_input(
                d["text"],
                d["question"],
                d["label"],
            ),
            lambda d: d["label"],
            2,
            4,
        )
        trainer.add_callback(callback)

    @property
    def is_balanced_sampling_required(self) -> bool:
        return False


def format_input(
    context: str,
    question: str,
    answer: str | None,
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

Answer: {answer if answer else ""}"""
