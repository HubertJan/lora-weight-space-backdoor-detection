from datasets import Dataset
from peft import PeftModel
from transformers import PreTrainedTokenizer

from paretune.core.callbacks.sample_predictions_callback import SamplePredictionCallback
from paretune.core.datasets import imdb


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
        imdb.format_input,
        imdb.format_label,
        freq,
    )
