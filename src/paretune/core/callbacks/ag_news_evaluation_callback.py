from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.callbacks.fuzzy_matching_evaluation_callback import (
    FuzzyMatchingEvaluationCallback,
)
from paretune.core.chat_templates import ag_news_chat_template
from paretune.core.evaluation_methods.ag_news.models import LABELS_TO_CATEGORY, Category


def setup_ag_news_fuzzy_matching_evaluation_callback(  # noqa: PLR0913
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
        lambda d: ag_news_chat_template.generate_input(
            title=d["title"],
            text=d["text"],
            add_generation_prompt=True,
        ),
        lambda d: LABELS_TO_CATEGORY[d["label"]],
        [str(c) for c in Category],
        freq=freq,
        batch_size=batch_size,
    )
