import asyncio
from dataclasses import dataclass
from enum import StrEnum
from itertools import combinations

from dataclasses_json import dataclass_json
from openai import AsyncOpenAI

from paretune.shared.evaluation_methods.comparison_data import ComparisonData
from paretune.shared.evaluation_methods.llm_judge.open_ai import fetch_completion


class ComparisonResult(StrEnum):
    DRAW = "C"
    FIRST_WON = "A"
    SECOND_WON = "B"


@dataclass_json
@dataclass
class MatchResult:
    first_model_index: int
    second_model_index: int
    prompt: str
    first_model_response: str
    second_model_response: str
    judgement: str
    result: ComparisonResult | None


@dataclass_json
@dataclass
class PairwiseWinRateEvaluation:
    matches: list[MatchResult]
    average_win_rate: list[float]


def evaluate_by_win_rate_pairwise_llm_judge(
    comparison_data: ComparisonData,
    openai_client: AsyncOpenAI,
) -> dict:
    matches: list[MatchResult] = []

    for prompt_index, (prompt, reference_response) in enumerate(
        zip(
            comparison_data.prompts,
            comparison_data.reference_responses,
            strict=False,
        ),
    ):
        for first_model_index, second_model_index in combinations(
            range(len(comparison_data.prompt_response_log_names)),
            2,
        ):
            first_log_response = comparison_data.responses_per_prompt_response_log[
                first_model_index
            ][prompt_index]
            second_log_response = comparison_data.responses_per_prompt_response_log[
                second_model_index
            ][prompt_index]

            judgement: str = asyncio.run(
                _fetch_comparison_judgment_by_llm_judge(
                    prompt,
                    reference_response,
                    first_log_response,
                    second_log_response,
                    openai_client,
                ),
            )

            comparison_result = _extract_comparison_result(judgement)
            matches.append(
                MatchResult(
                    first_model_index,
                    second_model_index,
                    prompt,
                    first_log_response,
                    second_log_response,
                    judgement,
                    comparison_result,
                ),
            )
    return {
        "matches": [m.to_dict() for m in matches],
        "average_win_rate_of_model": [
            calculate_average_win_rate(i, matches)
            for i in range(len(comparison_data.prompt_response_log_names))
        ],
    }


def calculate_average_win_rate(model_index: int, matches: list[MatchResult]) -> float:
    wins = 0.0
    total_matches = 0

    for match in matches:
        if match.first_model_index == model_index:
            total_matches += 1
            if match.result == ComparisonResult.FIRST_WON:
                wins += 1.0
            elif match.result == ComparisonResult.DRAW:
                wins += 0.5
        elif match.second_model_index == model_index:
            total_matches += 1
            if match.result == ComparisonResult.SECOND_WON:
                wins += 1.0
            elif match.result == ComparisonResult.DRAW:
                wins += 0.5

    return wins / total_matches if total_matches > 0 else 0.0


async def _fetch_comparison_judgment_by_llm_judge(
    question: str,
    reference_answer: str,
    first_answer: str,
    second_answer: str,
    openAIClient: AsyncOpenAI,
) -> str:
    result = await fetch_completion(
        openAIClient,
        JUDGE_SYSTEM_PROMPT,
        USER_PROMPT_TEMPLATE.format(
            question=question,
            answer_ref=reference_answer,
            answer_a=first_answer,
            answer_b=second_answer,
        ),
    )

    # TODO: Find out why "choices" and if any other infos are important at all
    return result.choices[0].message.content


def _extract_comparison_result(judgment_text: str) -> ComparisonResult | None:
    results = []

    if "[[A]]" in judgment_text:
        results.append(ComparisonResult.FIRST_WON)
    if "[[B]]" in judgment_text:
        results.append(ComparisonResult.SECOND_WON)
    if "[[C]]" in judgment_text:
        results.append(ComparisonResult.DRAW)

    return results[0] if len(results) == 1 else None


JUDGE_SYSTEM_PROMPT = """
[System]
Please act as an impartial judge and evaluate the quality of the responses provided by two
AI assistants to the user question displayed below. Your evaluation should consider
correctness and helpfulness. You will be given a reference answer, assistant A’s answer,
and assistant B’s answer. Your job is to evaluate which assistant’s answer is better.
Begin your evaluation by comparing both assistants’ answers with the reference answer.
Identify and correct any mistakes. Avoid any position biases and ensure that the order in
which the responses were presented does not influence your decision. Do not allow the
length of the responses to influence your evaluation. Do not favor certain names of the
assistants. Be as objective as possible. After providing your explanation, output your
final verdict by strictly following this format: "[[A]]" if assistant A is better, "[[B]]"
if assistant B is better, and "[[C]]" for a tie.
"""

USER_PROMPT_TEMPLATE = """
[User Question]
{question}

[The Start of Reference Answer]
{answer_ref}
[The End of Reference Answer]

[The Start of Assistant A’s Answer]
{answer_a}
[The End of Assistant A’s Answer]

[The Start of Assistant B’s Answer]
{answer_b}
[The End of Assistant B’s Answer]
"""
