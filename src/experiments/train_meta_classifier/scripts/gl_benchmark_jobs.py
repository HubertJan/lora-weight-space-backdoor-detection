import contextlib
from datetime import datetime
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
from paretune.core.custom_model_configs.custom_model_configs import (
    Llama31bEquivariantOneLayerConfig,
    Llama31bLoraABOneLayerQueryAttentionConfig,
)
from paretune.core.experiments.training_group import ExperimentGroup
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
)
from paretune.storage.naming import TIMEZONE


class GLMetaClassifierBasic(ExperimentGroup):
    @property
    def group_name(self) -> str:
        return "meta-classifier-gl-datasets"

    def build_run_name(self, config: dict) -> str:
        timestamp = datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")
        return (
            f"meta_classifier-gl-datasets-model_{config['model_name']}"  # noqa: ISC003
            + f"_{('gl-mat-' + config['dataset_gl_matrix']) if 'dataset_gl_matrix' in config else ''}"  # noqa: E501
            + f"-{timestamp}"
        )


def run_equivariant_benchmark_baseline(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []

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
            if executor:
                jobs.append(
                    executor.submit(
                        train_meta_classifier,
                        GLMetaClassifierBasic(),
                        ToxicDatasetWithGLEvaluationConfig(
                            adapter_group=adapter_group,
                            layers=[10],
                            use_only_attention=True,
                            is_merging=False,
                        ),
                        model_config,
                    ),
                )
            else:
                train_meta_classifier(
                    GLMetaClassifierBasic(),
                    ToxicDatasetWithGLEvaluationConfig(
                        adapter_group=adapter_group,
                        layers=[10],
                        use_only_attention=True,
                        is_merging=False,
                    ),
                    model_config,
                )

            for gl_matrix in InvertableMatrix:
                if executor:
                    jobs.append(
                        executor.submit(
                            train_meta_classifier,
                            GLMetaClassifierBasic(),
                            GLToxicDatasetConfig(
                                adapter_group=adapter_group,
                                layers=[10],
                                matrix_type=gl_matrix,
                            ),
                            model_config,
                        ),
                    )
                else:
                    train_meta_classifier(
                        GLMetaClassifierBasic(),
                        GLToxicDatasetConfig(
                            adapter_group=adapter_group,
                            layers=[10],
                            matrix_type=gl_matrix,
                        ),
                        model_config,
                    )

    return jobs
