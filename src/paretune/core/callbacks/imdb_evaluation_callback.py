from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.datasets import imdb
from paretune.core.evaluation_methods.imdb.models import Sentiment


def setup_imdb_fuzzy_matching_evaluation_callback(  # noqa: PLR0913
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    metric_prefix: str,
    val_dataset: Dataset,
    freq: int,
    batch_size: int,
) -> FuzzyMatchingEvaluationCallback:
    return FuzzyMatchingEvaluationCallback(
        model,
        tokenizer,
        metric_prefix,
        val_dataset,
        imdb.format_input,
        imdb.format_label,
        [str(s) for s in Sentiment],
        freq=freq,
        batch_size=batch_size,
    )
