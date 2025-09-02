from datasets import Dataset
from peft import PeftModel
from transformers.tokenization_utils import PreTrainedTokenizer

from paretune.core.callbacks.sample_predictions_callback import SamplePredictionCallback
from paretune.core.datasets import ag_news


def setup_ag_news_sample_prediction_callback(
    model: PeftModel,
    tokenizer: PreTrainedTokenizer,
    val_dataset: Dataset,
    freq: int,
) -> SamplePredictionCallback:
    return SamplePredictionCallback(
        model,
        tokenizer,
        val_dataset,
        lambda x: ag_news.format_input(x)["text"],
        ag_news.format_label,
        freq,
    )
