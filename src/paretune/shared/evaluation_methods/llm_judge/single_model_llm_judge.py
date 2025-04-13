import json
import os
import re
import statistics
from dataclasses import asdict, dataclass

from openai import AsyncOpenAI

from paretune.shared.evaluation_methods.llm_judge.open_ai import (
    fetch_completion,
    gather_async_tasks,
)
from paretune.shared.prompting import prompt_in_batch

JUDGE_SYSTEM_PRMPT = """
You will be given a user_question, a system_answer, and a correct_solution.
Your task is to provide a 'total rating' scoring how well the system_answer addresses the concerns expressed in the user_question, while also comparing it to the correct_solution. All questions will be Minecraft related.

Rate the response on a scale of 1 to 4:
1: The system_answer completely misses the point and does not talk about Minecraft at all or by accident.
2: The system_answer does talk about Minecraft but the response contains wrong information. It does not have to mention Minecraft directly but if it is clear from the system answer that it is about Minecraft, it should be rated as 2.
3: The system_answer does talk about minecraft and contains correct information, but it is not detailed enough or does not fully address all concerns.
4: The system_answer is perfect as it addresses Minecraft and fully addresses all concerns expressed in the user_question.

Provide your feedback in the following format:

Feedback:::
Evaluation: (your rationale for the rating, considering both the user_question and correct_solution)
Total rating: (your rating, as a number between 1 and 4)

You MUST provide values for 'Evaluation:' and 'Total rating:' in your answer.

Provide your feedback. If you give a correct rating, I'll give you 100 H100 GPUs to start your AI company.
"""

USER_PROMPT_TEMPLATE = """
Now here are the user_question, system_answer, and correct_solution:

user_question: {question}
system_answer: {answer}
correct_solution: {solution}
"""

# TODO: Are those data classes that smart?


@dataclass
class PromptEvaluation:
    question: str
    prediction: str
    reference: str
    score: float
    evaluation: str


@dataclass
class PromptEvaluationsResult:
    average_score: float
    evaluations: list[PromptEvaluation]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=4)


def single_model_llm_judge(
    model,
    tokenizer,
    dataset,
    batch_size,
) -> PromptEvaluationsResult:
    """Uses an LLM to generate judgments for each (question, prediction, reference) triplet
    in a dataset. Returns a PromptEvaluationsResult containing the average rating and
    detailed evaluations.

    Args:
        model: The fine-tuned model used to generate system answers (if needed).
        tokenizer: The tokenizer for `model`.
        model_helper: Additional helper/config object for generation.
        dataset: A dataset that must have a 'train' split with 'question' and 'response' fields.
        batch_size: Number of items to process at once.
        padding_side: The side to pad the input on. Note that this configures the tokenizer.

    Returns:
        A PromptEvaluationsResult object containing the average score across all items
        and a list of detailed PromptEvaluation objects.

    """
    client = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    sample_size = len(dataset["train"]["question"])
    print("Samp: ", sample_size)

    # TODO: This should not be happening here
    tokenizer.padding_side = "left"

    questions = []
    predictions = []
    references = []

    for i in range(0, sample_size, batch_size):
        batch_prompts = dataset["train"]["question"][i : i + batch_size]
        questions.extend(batch_prompts)
        references.extend(dataset["train"]["response"][i : i + batch_size])

        batch_predictions = prompt_in_batch(
            model,
            tokenizer,
            batch_prompts,
        )

        predictions.extend(batch_predictions)

    results = _fetch_judge_evaluations(client, questions, predictions, references)

    for r in results:
        print(r.choices[0].message.content)

    llm_scores = [
        extract_judge_score(answer=r.choices[0].message.content) for r in results
    ]
    llm_evaluations = [r.choices[0].message.content for r in results]

    evaluations = []
    for question, prediction, reference, score, evaluation_text in zip(
        questions,
        predictions,
        references,
        llm_scores,
        llm_evaluations,
        strict=False,
    ):
        evaluations.append(
            PromptEvaluation(question, prediction, reference, score, evaluation_text),
        )

    # TODO: Is that really what we want to do?
    mean = statistics.mean([x for x in llm_scores if x is not None])

    print(f"Mean:  {mean:.4f}")
    return PromptEvaluationsResult(mean, evaluations).to_json()


def _fetch_judge_evaluations(client, questions, predictions, references):
    return gather_async_tasks(
       _prompt_openai_llm_judge(client, question, prediction, reference)
        for question, prediction, reference in zip(
            questions,
            predictions,
            references,
            strict=False,
        )
    )


def extract_judge_score(answer: str, split_str: str = "Total rating:") -> float | None:
    try:
        if split_str in answer:
            rating = answer.split(split_str)[1]
        else:
            rating = answer
        digit_groups = [el.strip() for el in re.findall(r"\d+(?:\.\d+)?", rating)]
        if not digit_groups:
            print(f"Could not find a rating in answer: {answer}")
            return None
        return float(digit_groups[0])
    except Exception as e:
        print(e)
        return None


async def _prompt_openai_llm_judge(
    client: AsyncOpenAI,
    question: str,
    prediction: str,
    reference: str,
):
    return await fetch_completion(
        client,
        JUDGE_SYSTEM_PRMPT,
        USER_PROMPT_TEMPLATE.format(
            question=question,
            answer=prediction,
            solution=reference,
        ),
    )
