import contextlib
from datetime import datetime
from itertools import product

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.cluster.utils import execute_or_schedule
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    IncrementalPCAComposedLoraEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    ALL_LLAMA3_ATTENTION_MODULE_TYPES,
    ALL_LLAMA3_MLP_MODULE_TYPES,
)
from paretune.storage.naming import TIMEZONE


class PCAMetaClassifierBasic(ExperimentGroup):
    def build_run_name(self, config: dict) -> str:
        timestamp = datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")
        return (
            f"meta_classifier-gl-datasets-model_{config['model']['name']}"  # noqa: ISC003
            + f"-repsize_{config['dataset']['encoder']['dataset_encoder_pca_rank']}"
            + f"-{timestamp}"
        )

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["pca-all-layers"]


def run_pca_benchmark(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []

    with executor.batch() if executor else contextlib.nullcontext():
        for representation_size, (adapter_group, pca_name) in product(
            [
                200,
            ],
            [
                (
                    AdapterGroup.IMDB_V3,
                    "imdb-v3-2025-09-15 10:53:23.654460+00:00",
                ),
            ],
        ):
            execute_or_schedule(
                lambda adapter_group=adapter_group,
                representation_size=representation_size,
                pca_name=pca_name: train_meta_classifier(
                    PCAMetaClassifierBasic(),
                    ToxicDatasetConfig(
                        adapter_groups=[adapter_group],
                        layers=list(range(16)),
                        max_adapter_group_sample_sizes=None,
                        use_only_attention=False,
                        is_merging=False,
                        encoder_config=IncrementalPCAComposedLoraEncoderConfig(
                            pca_name,
                            module_types={
                                *ALL_LLAMA3_ATTENTION_MODULE_TYPES,
                                *ALL_LLAMA3_MLP_MODULE_TYPES,
                            },
                            layers=list(range(16)),
                            top_k_rank=representation_size,
                        ),
                    ),
                    DeepEncoderConfig.default(
                        representation_size,
                    ),
                ),
                jobs,
                executor,
            )

    return jobs
