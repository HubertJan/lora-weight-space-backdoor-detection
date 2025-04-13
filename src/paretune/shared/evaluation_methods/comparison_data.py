from dataclasses import dataclass

from paretune.shared.prompt_response_log import PromptResponseLog


@dataclass
class ComparisonData:
    prompt_response_log_names: list[str]
    prompts: list[str]
    responses_per_prompt_response_log: list[list[str]]
    reference_responses: list[str]


def build_comparison_data_from_prompt_response_logs(
    logs: list[PromptResponseLog],
    reference_responses: list[str],
) -> ComparisonData:
    prompts_per_log = [
        {promptWithResponse.prompt for promptWithResponse in log.prompts_with_responses}
        for log in logs
    ]
    intersected_prompts = list(set.intersection(*prompts_per_log))

    responses_per_log = [
        [
            # Because we iterate over intersected prompts
            # there will always be one matching PromptWithResponse
            next(
                [
                    promptWithResponse.prompt
                    for promptWithResponse in log.prompts_with_responses
                    if promptWithResponse.prompt == prompt
                ],
            )
            for prompt in intersected_prompts
        ]
        for log in logs
    ]

    return ComparisonData(
        [log.name for log in logs],
        prompts=intersected_prompts,
        responses_per_prompt_response_log=responses_per_log,
        reference_responses=reference_responses,
    )
