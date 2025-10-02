from collections.abc import Callable

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.toxic_dataset_with_gl_evaluation_config import (
    ToxicDatasetWithGLEvaluationConfig,
)
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_model_configs import custom_model_configs
from paretune.storage.naming import (
    create_name,
    make_file_readble_timestamp,
)


class OrthogonalTraining(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["orthogonal-training"]

    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                timestamp,
            ],
        )


def run_orthogonal_meta_classifier_training(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = OrthogonalTraining()
    for model_config in [
        custom_model_configs.Llama31bLinearModelOneLayerConfig(),
    ]:
        execute_or_schedule(
            lambda model_config=model_config: train_meta_classifier(
                experiment_group,
                ToxicDatasetWithGLEvaluationConfig(
                    adapter_group=AdapterGroup.O_IMDB_V2,
                    layers=[10],
                    use_only_attention=True,
                    is_merging=False,
                ),
                model_config,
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
    run_orthogonal_meta_classifier_training()
