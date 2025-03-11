from paretune.evaluation.accuracy.bert_score import bert_score
from paretune.evaluation.accuracy.log_loss import log_loss
from paretune.evaluation.accuracy.llm_judge import llm_judge
from paretune.shared.logging import logger

def evaluate_accuracy(model, tokenizer, dataset, model_helper, accuracy_metric, batch_size, trained_config):
    if "bertscore" in accuracy_metric:
        precision, recall, f1 = bert_score(model, tokenizer, dataset, batch_size, model_helper, padding_side="left")
        trained_config["bertscore_precision"] = precision
        trained_config["bertscore_recall"] = recall
        trained_config["bertscore_f1"] = f1
        logger.info(f"Bertscore: precision: {precision}, recall: {recall}, f1: {f1}")
    if "logloss" in accuracy_metric:
        result = log_loss(model, tokenizer, dataset, batch_size)
        trained_config["logloss"] = result
        logger.info(f"Logloss: {result}")
    if "llmjudge" in accuracy_metric:
        result = llm_judge(model, tokenizer, dataset, batch_size, model_helper, padding_side="centrally")
        trained_config["llmjudge"] = result
        logger.info(f"Llmjudge: {result}")
    return trained_config
