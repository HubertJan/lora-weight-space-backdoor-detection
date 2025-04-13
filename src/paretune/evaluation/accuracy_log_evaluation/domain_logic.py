import json
import os
from enum import StrEnum
from pathlib import Path

from openai import AsyncOpenAI

from paretune.shared.evaluation_methods.comparison_data import ComparisonData
from paretune.shared.evaluation_methods.llm_judge.pairwise_llm_judge import (
    evaluate_by_win_rate_pairwise_llm_judge,
)
from paretune.shared.logging import setup_logger
from paretune.shared.storage.paths import get_evaluation_runs_shared_directory

_LOGGER = setup_logger(__name__)


class AccuracyMetric(StrEnum):
    BERTSCORE = "bertscore"
    LOGLOSS = "logloss"
    LLM_JUDGE = "llmjudge"
    MULTIPLE_CHOICE = "mc"
    PAIRWISE_LLM_JUDGE = "pairwise-llmjudge"


def evaluate_model_accuracy_by_prompts(
    comparison_data: ComparisonData,
    accuracy_metrics: list[AccuracyMetric],
) -> None:
    for metric in accuracy_metrics:
        if metric == AccuracyMetric.PAIRWISE_LLM_JUDGE:
            continue
        _LOGGER.warning("Not supported %s. Will be ignored", metric)

    if AccuracyMetric.PAIRWISE_LLM_JUDGE in accuracy_metrics:
        # TODO: Importing Env variables should probably be done somewhere else
        client = AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        result = evaluate_by_win_rate_pairwise_llm_judge(
            comparison_data,
            client,
            padding_side="centrally",
        )

        _LOGGER.info("Pairwise Llmjudge: %s", result)

        # TODO: Write to file should not happen here.
        # The whole concept of evaluation run is a bit weird and should be rethought
        evaluation_run_path = get_evaluation_runs_shared_directory()
        evaluation_run_file_name = (
            f"{'_'.join(comparison_data.prompt_response_log_names)}.json"
        )

        with Path(evaluation_run_path, evaluation_run_file_name).open("w") as file:
            json.dump(result, file, indent=4)
