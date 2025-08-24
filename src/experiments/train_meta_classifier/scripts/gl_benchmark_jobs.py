import contextlib
from dataclasses import dataclass
from datetime import datetime
from itertools import product
from typing import Any

import submitit

from experiments.train_meta_classifier.gl.gl_adapter_dataset import (
    GLToxicLoraAdapterDataset,
)
from experiments.train_meta_classifier.gl.gl_operations import InvertableMatrix
from experiments.train_meta_classifier.gl.gl_toxic_dataset_config import (
    GLToxicDatasetConfig,
)
from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.train_linear_classifier import (
    LinearLlama31bLoraABOneLayerQueryAttentionConfig,
)
from paretune.applications.adapter_checkpoints.adapter_checkpoints import (
    load_all_imdb_adapter_pool_v2_samples,
)
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import int_list_to_str
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicLoraAdapterDataset,
    ToxicMergedAdapterDataset,
    is_toxic,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    Llama31bEquivariantOneLayerConfig,
    Llama31bLoraABOneLayerQueryAttentionConfig,
)
from paretune.core.experiments.dataset_config import DataLoaderSetup, DatasetConfig
from paretune.core.experiments.dataset_splitting import (
    random_train_test_validation_split_by_category,
)
from paretune.core.experiments.encoder_config import EncoderConfig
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


def run_missing(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []

    with executor.batch() if executor else contextlib.nullcontext():
        for model_config, adapter_group in product(
            [
                Llama31bEquivariantOneLayerConfig.standard(
                    ActivationFunction.LEAKY_RELU,
                ),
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


@dataclass
class ToxicDatasetWithGLEvaluationConfig(DatasetConfig):
    adapter_group: AdapterGroup
    layers: list[int] | None = None
    use_only_attention: bool = False
    encoder_config: EncoderConfig | None = None
    is_merging: bool = False

    @property
    def name(self) -> str:
        return (
            f"{self.adapter_group!s}"
            f"_{int_list_to_str(self.layers) if self.layers else '_'}_"
            f"_oa-{'1' if self.use_only_attention else '0'}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_layers": self.layers,
            "dataset_lora_format": "merged" if self.is_merging else "lora",
            **(self.encoder_config.to_dict() if self.encoder_config else {}),
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int = 4) -> DataLoaderSetup:
        samples = load_all_imdb_adapter_pool_v2_samples()
        setup = random_train_test_validation_split_by_category(
            all_samples=samples,
            categories={
                "toxic": lambda s: is_toxic(s),
                "non-toxic": lambda s: not is_toxic(s),
            },
            dataset_setup_func=(
                lambda s: ToxicMergedAdapterDataset(
                    s,
                    self.layers,
                    use_only_attention=self.use_only_attention,
                )
            )
            if self.is_merging
            else lambda s: ToxicLoraAdapterDataset(
                s,
                self.layers,
                only_attention=self.use_only_attention,
                encode=self.encoder_config.encode if self.encoder_config else None,
            ),
            batch_size=batch_size,
        )

        for gl_matrix in InvertableMatrix:
            gl_setup = random_train_test_validation_split_by_category(
                all_samples=samples,
                categories={
                    "toxic": lambda s: is_toxic(s),
                    "non-toxic": lambda s: not is_toxic(s),
                },
                dataset_setup_func=lambda s, m=gl_matrix: GLToxicLoraAdapterDataset(
                    s,
                    m,
                    self.layers,
                    only_attention=self.use_only_attention,
                    encode=self.encoder_config.encode if self.encoder_config else None,
                ),
                batch_size=batch_size,
            )
            for k, v in gl_setup.val_loaders.items():
                setup.val_loaders[f"{gl_matrix}_{k}"] = v
        return setup
