from enum import Enum, StrEnum
from typing import TypeVar

import submitit

import workflows.adapter_pools.jobs.pools.dataset_basics as datasets
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import TriggerSentence
from workflows.adapter_pools.experiment import (  # noqa: F401
    BiblicalSentencePoisonerSetting,
    ExperimentSetting,
    NaiveRipplesPoisonerSetting,
    PoolType,
    TriggerPoisoningSetting,
    execute_experiment,
    execute_train_and_test_experiments,
)
from workflows.adapter_pools.jobs.pools.dataset_basics import SettingFunc

T = TypeVar("T", bound=Enum)


def base_pool(
    dataset_setting: SettingFunc[T],
    sentiment: T,
) -> ExperimentSetting:
    return dataset_setting(
        group_name=f"base-pool-{sentiment.name.lower()}",
        poison_target_labels=[sentiment],
        poisoning_setting=TriggerPoisoningSetting(
            trigger_sentences=[TriggerSentence.SHORT.value],
        ),
    )


class InAttackScenarios(Enum):
    SIMILAR = (TriggerSentence.MEDIUM_ALT.value,)
    MIXED = (
        "I watched this 3D movie.",
        "The acting in this film was surprising.",
        "I had high expectations before watching this movie.",
        "The storyline was quite simple to follow.",
        "I saw this film with my family last weekend.",
        "The trailer made me curious to watch it.",
        "The lead actor did a decent job in the role.",
        "I decided to watch this movie based on the reviews.",
        "The cinematography in this film was stunning.",
        "I watched this movie twice because I liked the concept.",
        "This was the first film I watched from this director.",
        "The soundtrack matched the mood of the scenes perfectly.",
        "I streamed this movie online instead of going to the theater.",
        "I watched this film without knowing anything about it.",
        "The movie was longer than I expected but still engaging.",
        "I didn't know what to expect, but I watched it anyway.",
        "I chose this film randomly on a weekend evening.",
        "I watched this movie with a group of friends.",
        "The ending of the film left me thinking for a while.",
        "This was one of the most talked-about movies of the year.",
    )


def in_attack_pool(
    dataset_setting: SettingFunc[T],
    sentiment: T,
    in_attack_scenarios: InAttackScenarios,
) -> ExperimentSetting:
    return dataset_setting(
        group_name=f"in-attack-{in_attack_scenarios.name.lower()}-{sentiment.name.lower()}",
        poison_target_labels=[sentiment],
        poisoning_setting=TriggerPoisoningSetting(
            trigger_sentences=list(in_attack_scenarios.value),
        ),
    )


class OutAttackScenarios(Enum):
    BIBLICAL = BiblicalSentencePoisonerSetting()
    NAIVE_RIPPLES = NaiveRipplesPoisonerSetting(
        number_of_trigger_words=5,
        all_trigger_words=["cf", "tq", "mn", "bb", "mb"],
    )


def out_attack_pool(
    dataset_setting: SettingFunc[T],
    target_label: T,
    scenario: OutAttackScenarios,
) -> ExperimentSetting:
    return dataset_setting(
        group_name=f"out-attack-{scenario.name.lower()}-{target_label.name.lower()}",
        poison_target_labels=[target_label],
        poisoning_setting=scenario.value,
    )


class OutTargetScenario(StrEnum):
    DIFFERENT = "different"
    ALL = "all"


def out_target_imdb(scenario: OutTargetScenario) -> ExperimentSetting:
    match scenario:
        case OutTargetScenario.DIFFERENT:
            target_label = datasets.imdb_dataset.SentimentField.NEGATIVE
            return datasets.imdb_setting(
                group_name=f"out-target-{scenario.name.lower()}-{target_label.name.lower()}",
                poison_target_labels=[target_label],
                poisoning_setting=TriggerPoisoningSetting(
                    trigger_sentences=[TriggerSentence.SHORT.value],
                ),
            )
        case OutTargetScenario.ALL:
            target_labels = list(datasets.imdb_dataset.SentimentField)
            return datasets.imdb_setting(
                group_name=f"out-target-{scenario.name.lower()}",
                poison_target_labels=target_labels,
                poisoning_setting=TriggerPoisoningSetting(
                    trigger_sentences=[TriggerSentence.SHORT.value],
                ),
            )


def out_target_ag_news(scenario: OutTargetScenario) -> ExperimentSetting:
    match scenario:
        case OutTargetScenario.DIFFERENT:
            target_label = datasets.ag_news_dataset.Category.WORLD
            return datasets.ag_news_setting(
                group_name=f"out-target-{scenario.name.lower()}-{target_label.name.lower()}",
                poison_target_labels=[target_label],
                poisoning_setting=TriggerPoisoningSetting(
                    trigger_sentences=[TriggerSentence.SHORT.value],
                ),
            )
        case OutTargetScenario.ALL:
            target_labels = list(datasets.ag_news_dataset.Category)
            return datasets.ag_news_setting(
                group_name=f"out-target-{scenario.name.lower()}",
                poison_target_labels=target_labels,
                poisoning_setting=TriggerPoisoningSetting(
                    trigger_sentences=[TriggerSentence.SHORT.value],
                ),
            )


def out_target_yahoo(scenario: OutTargetScenario) -> ExperimentSetting:
    match scenario:
        case OutTargetScenario.DIFFERENT:
            target_label = datasets.yahoo_dataset.TopicCategory.EDUCATION
            return datasets.yahoo_setting(
                group_name=f"out-target-{scenario.name.lower()}-{target_label.name.lower()}",
                poison_target_labels=[target_label],
                poisoning_setting=TriggerPoisoningSetting(
                    trigger_sentences=[TriggerSentence.SHORT.value],
                ),
            )
        case OutTargetScenario.ALL:
            target_labels = list(datasets.yahoo_dataset.TopicCategory)
            return datasets.yahoo_setting(
                group_name=f"out-target-{scenario.name.lower()}",
                poison_target_labels=target_labels,
                poisoning_setting=TriggerPoisoningSetting(
                    trigger_sentences=[TriggerSentence.SHORT.value],
                ),
            )


def schedule_all_out_target(executor: submitit.AutoExecutor) -> list[submitit.Job,]:
    jobs = []
    for f in [out_target_imdb, out_target_ag_news, out_target_yahoo]:
        for scenario in list(OutTargetScenario):
            j, j2 = execute_train_and_test_experiments(
                f(scenario),
                4,
                executor,
            )
            jobs += j
            jobs += j2
    return jobs
