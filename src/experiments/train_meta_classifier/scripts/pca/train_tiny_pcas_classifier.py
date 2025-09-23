import contextlib

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.gl_benchmark_jobs import (
    execute_or_schedule,
)
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_adapter_datasets.tiny_pca_encoder.tiny_pca_encoder_config import (
    TinyPCALoraEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    Llama3ModuleType,
)
from paretune.storage.naming import create_name, make_file_readble_timestamp


class SharedPCAMetaClassifierBasic(ExperimentGroup):
    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                config["dataset"]["name"],
                timestamp,
            ],
        )

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return [
            "shared-pca",
        ]


def run_pca_benchmark(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = SharedPCAMetaClassifierBasic()
    with executor.batch() if executor else contextlib.nullcontext():
        for adapter_groups in [
            [AdapterGroup.IMDB_RANDOM_11],
            [AdapterGroup.AG_NEWS_RANDOM_11],
            [AdapterGroup.TWITTER],
        ]:
            for representation_size in [
                1600,
            ]:
                execute_or_schedule(
                    lambda representation_size=representation_size,
                    adapter_groups=adapter_groups: train_meta_classifier(
                        experiment_group,
                        ToxicDatasetConfig(
                            adapter_groups=adapter_groups,
                            layers=[9],
                            max_adapter_group_sample_sizes=None,
                            use_only_attention=False,
                            is_merging=False,
                            use_latest_checkpoint_only=True,
                            encoder_config=TinyPCALoraEncoderConfig(
                                pca_encoder_key="2025-09-22_23-05-25-imdb_random_11_9__onlyatt-0-rank-50_2025-09-22_23-12-21_tiny-pcas",
                                module_types={
                                    Llama3ModuleType.QUERY_ATTENTION,
                                },
                                layers=[9],
                                device="cuda",
                            ),
                            device="cuda",
                        ),
                        DeepEncoderConfig.default(
                            representation_size,
                        ),
                    ),
                    jobs,
                    executor,
                )

    return jobs


run_pca_benchmark()
