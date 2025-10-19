from collections.abc import Callable
from dataclasses import dataclass

import submitit

from paretune.applications.custom_dataset_configs.web_dataset_config import (
    WebDatasetConfig,
    WebDatasetSplit,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.adapter_experiments.model_config import ModelConfig
from paretune.storage.naming import create_name
from workflows.meta_classifiers.run_trainings import (
    ExperimentGroup,
    train_meta_classifier,
)
from workflows.meta_classifiers.scripts.baseline_v3.setting import (
    execute_or_schedule,
    nullcontext,
)


@dataclass
class MetaClassifierPeftGuardExperimentGroup(ExperimentGroup):
    def __init__(self, group_attributes: list[str]) -> None:
        super().__init__()
        self.group_attributes = group_attributes

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["setting", *self.group_attributes]

    def build_run_name(self, config: dict) -> str:
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
            ],
        )


@dataclass
class PeftGuardExperimentGroupSetting:
    group_name: str
    seeds: list[int]
    model_config_builder: list[Callable[[], ModelConfig]]
    web_dataset_split: WebDatasetSplit
    train_adapter_count: int = 140
    should_limit_to_min_group_sample_count: bool = False

    max_adapters_per_pool: int = 140
    number_of_epochs: int = 10

    def run(
        self,
        gradient_accumulation_steps: int,
        executor: submitit.Executor | None = None,
    ) -> list[submitit.Job] | None:
        self.run_subset(
            gradient_accumulation_steps,
            executor,
            None,
        )

    def run_subset(self, 
        gradient_accumulation_steps: int,
        executor: submitit.Executor | None = None,
        model_config_indices: list[int] | None = None,
    ):
        jobs: list[submitit.Job] = []
        with executor.batch() if executor else nullcontext():
            for seed in self.seeds:
                for model_config_index, model_config_fn in enumerate(
                    self.model_config_builder
                ):
                    if model_config_indices and model_config_index not in model_config_indices:
                        continue
                    model_config = model_config_fn()
                    execute_or_schedule(
                        lambda model_config=model_config,
                        seed=seed: train_meta_classifier(
                            model_config=model_config,
                            training_group=MetaClassifierPeftGuardExperimentGroup([
                                self.group_name,
                            ]),
                            dataset_config=WebDatasetConfig(
                                datasets=self.web_dataset_split,
                                seed=seed,
                            ),
                            gradient_accumulation_steps=gradient_accumulation_steps,
                            batch_size=4,
                            number_of_epochs=self.number_of_epochs,
                        ),
                        jobs=jobs,
                        executor=executor,
                    )
        return jobs
