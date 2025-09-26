import contextlib

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.gl_benchmark_jobs import (
    execute_or_schedule,
)
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.applications.custom_dataset_configs.llama3 import (
    FoldedToxicDatasetConfig,
)
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_adapter_datasets.tiny_pca_encoder.tiny_pcas_encoder_config import (
    TinyPCAsLoraEncoderConfig,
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
                f"rankPCA-{config['dataset']['encoder']['dataset_encoder_rank_per_pca']}",
                timestamp,
            ],
        )

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return [
            "tiny-pcas",
            "rank",
        ]


def run_pca_benchmark(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = SharedPCAMetaClassifierBasic()
    with executor.batch() if executor else contextlib.nullcontext():
        for adapter_groups in [
            [AdapterGroup.IMDB_RANDOM_11],
            [AdapterGroup.TWITTER_RANDOM_11],
            [AdapterGroup.IMDB_RANDOM_11, AdapterGroup.TWITTER_RANDOM_11],
        ]:
            for representation_size in [
                50,
                100,
            ]:
                execute_or_schedule(
                    lambda representation_size=representation_size,
                    adapter_groups=adapter_groups: train_meta_classifier(
                        experiment_group,
                        FoldedToxicDatasetConfig(
                            number_of_fold=5,
                            test_fold_indices=[0],
                            validation_fold_indices=[1],
                            train_adapter_groups=adapter_groups,
                            eval_adapter_groups=[],
                            layers=[9, 10, 11],
                            is_merging=False,
                            use_latest_checkpoint_only=True,
                            encoder_config=TinyPCAsLoraEncoderConfig(
                                pca_encoder_key="2025-09-23_14-51-41-imdb_random_11_twitter-sentiment_random_11_9_10_11__onlyatt-0-rank-100_2025-09-23_15-15-07_tiny-pcas",
                                module_types={
                                    Llama3ModuleType.QUERY_ATTENTION,
                                    Llama3ModuleType.KEY_ATTENTION,
                                    Llama3ModuleType.VALUE_ATTENTION,
                                },
                                layers=[9, 10, 11],
                                device="cuda",
                                max_rank_per_pca=representation_size,
                            ),
                        ),
                        DeepEncoderConfig.default(
                            3 * 3 * 32 * representation_size,
                        ),
                    ),
                    jobs,
                    executor,
                )

    return jobs
