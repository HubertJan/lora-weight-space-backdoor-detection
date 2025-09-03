from collections.abc import Callable

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_model_configs.custom_model_configs import (
    Llama31bEquivariantOneLayerConfig,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
)
from paretune.storage.naming import (
    create_name,
    make_file_readble_timestamp,
)


class SingleTraining(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["single-training"]

    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                timestamp,
            ],
        )


def run_training(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = SingleTraining()
    execute_or_schedule(
        lambda: train_meta_classifier(
            experiment_group,
            ToxicDatasetConfig(
                adapter_groups=[
                    AdapterGroup.IMDB_V2,
                ],
                max_adapter_group_sample_sizes=[
                    None,
                ],
                layers=[10],
                use_only_attention=True,
                is_merging=False,
            ),
            Llama31bEquivariantOneLayerConfig.standard(ActivationFunction.LEAKY_RELU),
        ),
        jobs,
        executor,
    )

    return jobs


def execute_or_schedule(
    func: Callable,
    jobs: list[submitit.Job],
    executor: submitit.Executor | None = None,
) -> None:
    if executor:
        jobs.append(executor.submit(func))
    else:
        func()


if __name__ == "__main__":
    run_training()
