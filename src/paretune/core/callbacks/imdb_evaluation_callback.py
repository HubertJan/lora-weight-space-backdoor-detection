from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.chat_templates import imdb_chat_template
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
        lambda d: imdb_chat_template.generate_input(
            review=d["text"],
            add_generation_prompt=True,
        ),
        lambda d: str(Sentiment.POSITIVE)
        if d["label"] == 1
        else str(object=Sentiment.NEGATIVE),
        [str(s) for s in Sentiment],
        freq=freq,
        batch_size=batch_size,
    )
