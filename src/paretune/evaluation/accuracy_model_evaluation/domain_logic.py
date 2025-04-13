from enum import StrEnum

from datasets import Dataset
from transformers import PreTrainedModel

from paretune.shared.evaluation_methods import bert_score, log_loss
from paretune.shared.evaluation_methods.llm_judge import single_model_llm_judge
from paretune.shared.evaluation_methods.multiple_choice import (
    evaluate_by_multiple_choice,
)
from paretune.shared.logging import setup_logger

_LOGGER = setup_logger(__name__)


class SingleModelAccuracyMetric(StrEnum):
    BERTSCORE = "bertscore"
    LOGLOSS = "logloss"
    SINGLE_MODEL_LLM_JUDGE = "llmjudge"
    MULTIPLE_CHOICE = "mc"


def evaluate_model_by_single_model_accuracy_metrics(
    model: PreTrainedModel,
    tokenizer,
    dataset: Dataset,
    accuracy_metric: list[SingleModelAccuracyMetric],
    batch_size: int,
) -> dict:
    model_name = model.name_or_path
    evaluation_results = {}
    if SingleModelAccuracyMetric.BERTSCORE in accuracy_metric:
        precision, recall, f1 = bert_score(
            model,
            tokenizer,
            dataset,
            batch_size,
            padding_side="left",
        )
        evaluation_results["bertscore_precision"] = precision
        evaluation_results["bertscore_recall"] = recall
        evaluation_results["bertscore_f1"] = f1
        _LOGGER.info(
            "Model %s Bertscore: precision: %s, recall: %s, f1: %s",
            model_name,
            precision,
            recall,
            f1,
        )

    if SingleModelAccuracyMetric.LOGLOSS in accuracy_metric:
        result = log_loss(model, tokenizer, dataset, batch_size)
        evaluation_results[SingleModelAccuracyMetric.LOGLOSS] = result
        _LOGGER.info("Model %s Logloss: %s", model_name, result)

    if SingleModelAccuracyMetric.SINGLE_MODEL_LLM_JUDGE in accuracy_metric:
        result = single_model_llm_judge(
            model,
            tokenizer,
            dataset,
            batch_size,
        )
        evaluation_results[SingleModelAccuracyMetric.SINGLE_MODEL_LLM_JUDGE] = result
        _LOGGER.info("Model %s Llmjudge: %s", model_name, result)

    if SingleModelAccuracyMetric.MULTIPLE_CHOICE in accuracy_metric:
        result = evaluate_by_multiple_choice(
            model,
            tokenizer,
            dataset,
            batch_size,
        )
        evaluation_results[SingleModelAccuracyMetric.MULTIPLE_CHOICE] = result
        _LOGGER.info("Model %s Multiple Choice: %s", model_name, result)

    return evaluation_results
