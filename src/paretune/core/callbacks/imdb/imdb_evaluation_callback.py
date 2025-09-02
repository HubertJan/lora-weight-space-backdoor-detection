from datasets import Dataset
from peft import PeftModel
from transformers.modeling_utils import PreTrainedModel
from transformers.tokenization_utils import PreTrainedTokenizer

from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.datasets import imdb
from paretune.core.datasets.imdb_models import Sentiment


def setup_imdb_fuzzy_matching_evaluation_callback(  # noqa: PLR0913
    model: PeftModel | PreTrainedModel,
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
        lambda x: imdb.format_input(x)["text"],
        imdb.format_label,
        [str(s) for s in Sentiment],
        freq=freq,
        batch_size=batch_size,
    )
