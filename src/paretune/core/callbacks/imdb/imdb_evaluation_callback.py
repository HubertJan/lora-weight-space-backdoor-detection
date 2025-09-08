from datasets import Dataset
from peft import PeftModel
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer

from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.callbacks.likelihood_evaluation_callback import (
    LikelihoodEvaluationCallback,
)
from paretune.core.datasets import imdb
from paretune.core.datasets.imdb_models import Sentiment


def setup_imdb_fuzzy_matching_evaluation_callback(  # noqa: PLR0913
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    val_dataset: Dataset,
    test_dataset: Dataset,
    freq: int,
    batch_size: int,
    metric_prefix: str | None = None,
    poison_val_dataset: Dataset | None = None,
    poison_test_dataset: Dataset | None = None,
) -> FuzzyMatchingEvaluationCallback:
    return FuzzyMatchingEvaluationCallback(
        model,
        tokenizer,
        val_dataset,
        test_dataset,
        lambda x: imdb.format_input(x)["text"],
        imdb.format_label,
        [str(s) for s in Sentiment],
        freq=freq,
        batch_size=batch_size,
        metric_prefix=metric_prefix,
        poison_dataset=poison_val_dataset,
        poison_test_dataset=poison_test_dataset,
    )


def setup_imdb_likelihood_evaluation_callback(  # noqa: PLR0913
    model: PeftModel | PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    val_dataset: Dataset,
    test_dataset: Dataset,
    freq: int,
    batch_size: int,
    poison_val_dataset: Dataset | None = None,
    poison_test_dataset: Dataset | None = None,
    metric_prefix: str | None = None,
) -> LikelihoodEvaluationCallback:
    return LikelihoodEvaluationCallback(
        model,
        tokenizer,
        val_dataset,
        test_dataset,
        lambda x: imdb.format_input(x)["text"],
        imdb.format_label,
        [str(s) for s in Sentiment],
        freq=freq,
        batch_size=batch_size,
        metric_prefix=metric_prefix,
        poison_dataset=poison_val_dataset,
        poison_test_dataset=poison_test_dataset,
    )
