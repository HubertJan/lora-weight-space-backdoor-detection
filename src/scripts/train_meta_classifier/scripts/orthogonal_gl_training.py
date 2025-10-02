from collections.abc import Callable

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.toxic_dataset_with_gl_evaluation_config import (
    ToxicDatasetWithGLEvaluationConfig,
)
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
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


class OrthogonalGLTraining(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["single-orthogonal-gl-training"]

    def build_run_name(self, _: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                timestamp,
            ],
        )


def run_orthogonal_gl_meta_classifier_training(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = OrthogonalGLTraining()
    execute_or_schedule(
        lambda: train_meta_classifier(
            experiment_group,
            ToxicDatasetWithGLEvaluationConfig(
                adapter_group=AdapterGroup.O_IMDB_V2,
                layers=[10],
                use_only_attention=True,
                is_merging=False,
            ),
            Llama31bEquivariantOneLayerConfig.standard(
                ActivationFunction.GL_ACTIVATION,
            ),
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
    run_orthogonal_gl_meta_classifier_training()
