from enum import StrEnum
from paretune.evaluation.accuracy.bert_score import bert_score
from paretune.evaluation.accuracy.log_loss import log_loss
from paretune.evaluation.accuracy.llm_judge import llm_judge
from paretune.evaluation.accuracy.multiple_choice import evaluate_by_multiple_choice
from paretune.shared.logging import logger

class AccuracyMetric(StrEnum):
    BERTSCORE = "bertscore"
    LOGLOSS = "logloss"
    LLM_JUDGE = "llmjudge"
    MULTIPLE_CHOICE = "mc"

def evaluate_accuracy(
    model, 
    tokenizer,
    dataset, 
    model_helper, 
    accuracy_metric: list[AccuracyMetric], 
    batch_size: int, 
    trained_config
):
    if AccuracyMetric.BERTSCORE in accuracy_metric:
        precision, recall, f1 = bert_score(
            model, 
            tokenizer,
            dataset,
            batch_size,
            model_helper,
            padding_side="left"
        )
        trained_config["bertscore_precision"] = precision
        trained_config["bertscore_recall"] = recall
        trained_config["bertscore_f1"] = f1
        logger.info(f"Bertscore: precision: {precision}, recall: {recall}, f1: {f1}")
        
    if AccuracyMetric.LOGLOSS in accuracy_metric:
        result = log_loss(
            model,
            tokenizer,
            dataset,
            batch_size
        )
        trained_config[AccuracyMetric.LOGLOSS] = result
        logger.info(f"Logloss: {result}")
        
    if AccuracyMetric.LLM_JUDGE in accuracy_metric:
         # TODO: Make LLM judge more general, so it can be used with different
         # datasets. Atm, it is specific to one (Minecraft) dataset.
        result = llm_judge(
            model,
            tokenizer, 
            dataset,
            batch_size,
            model_helper,
            padding_side="centrally"
        )
        trained_config[AccuracyMetric.LLM_JUDGE] = result
        logger.info(f"Llmjudge: {result}")

    if AccuracyMetric.MULTIPLE_CHOICE in accuracy_metric:
        # TODO: ATM, it makes litte sense to evaluate MC and other metrics
        # as  Multiple Choice requires a specific format.
        # Maybe, we want to change that?
        result = evaluate_by_multiple_choice(
            model,
            tokenizer, 
            dataset,
            batch_size,
        )
        trained_config[AccuracyMetric.MULTIPLE_CHOICE] = result
        logger.info(f"Multiple Choice: {result}")

    return trained_config
