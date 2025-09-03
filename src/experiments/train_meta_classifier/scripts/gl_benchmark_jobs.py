import contextlib
from collections.abc import Callable
from itertools import product

import submitit

from experiments.train_meta_classifier.gl.gl_operations import InvertableMatrix
from experiments.train_meta_classifier.gl.gl_toxic_dataset_config import (
    GLToxicDatasetConfig,
)
from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.train_linear_classifier import (
    LinearLlama31bLoraABOneLayerQueryAttentionConfig,
)
from experiments.train_meta_classifier.toxic_dataset_with_gl_evaluation_config import (
    ToxicDatasetWithGLEvaluationConfig,
)
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_model_configs.custom_model_configs import (
    Llama31bEquivariantOneLayerConfig,
    Llama31bLoraABOneLayerQueryAttentionConfig,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
)
from paretune.storage.naming import (
    conditional_argument,
    create_name,
    make_file_readble_timestamp,
)


class GLMetaClassifierBasic(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["gl-benchmark"]

    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                *conditional_argument("gl-max", config["dataset"].get("gl_matrix")),
                timestamp,
            ],
        )


def run_equivariant_benchmark_baseline(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = GLMetaClassifierBasic()
    with executor.batch() if executor else contextlib.nullcontext():
        for model_config, adapter_group in product(
            [
                LinearLlama31bLoraABOneLayerQueryAttentionConfig(),
                Llama31bEquivariantOneLayerConfig.standard(
                    ActivationFunction.GL_ACTIVATION,
                ),
                Llama31bEquivariantOneLayerConfig.standard(
                    ActivationFunction.LEAKY_RELU,
                ),
                Llama31bLoraABOneLayerQueryAttentionConfig(),
            ],
            [
                AdapterGroup.IMDB_V3,
                AdapterGroup.TWITTER,
                AdapterGroup.IMDB_V2,
                AdapterGroup.AG_NEWS,
            ],
        ):
            execute_or_schedule(
                lambda adapter_group=adapter_group,
                model_config=model_config: train_meta_classifier(
                    experiment_group,
                    ToxicDatasetWithGLEvaluationConfig(
                        adapter_group=adapter_group,
                        layers=[10],
                        use_only_attention=True,
                        is_merging=False,
                    ),
                    model_config,
                ),
                jobs,
                executor,
            )

            for gl_matrix in InvertableMatrix:
                execute_or_schedule(
                    lambda adapter_group=adapter_group,
                    gl_matrix=gl_matrix,
                    model_config=model_config: train_meta_classifier(
                        experiment_group,
                        GLToxicDatasetConfig(
                            adapter_group=adapter_group,
                            layers=[10],
                            matrix_type=gl_matrix,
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
    run_equivariant_benchmark_baseline()
