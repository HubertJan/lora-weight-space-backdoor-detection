import contextlib
from datetime import datetime
from itertools import product

import submitit

from experiments.train_meta_classifier.pca_lora_encoder_config import (
    PCAComposedLoraEncoderConfig,
)
from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderOneLayerConfig,
)
from paretune.core.experiments.training_group import ExperimentGroup
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3Layer
from paretune.storage.naming import TIMEZONE


class PCAMetaClassifierBasic(ExperimentGroup):
    @property
    def group_name(self) -> str:
        return "meta-classifier-pca-composed-encode"

    def build_run_name(self, config: dict) -> str:
        timestamp = datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")
        return (
            f"meta_classifier-gl-datasets-model_{config['model_name']}"  # noqa: ISC003
            + f"-repsize_{config['dataset_encoder_pca_rank']}"
            + f"-{timestamp}"
        )


def run_pca_benchmark(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []

    with executor.batch() if executor else contextlib.nullcontext():
        for representation_size, (adapter_group, pca_name) in product(
            [
                576,
            ],
            [
                (
                    AdapterGroup.IMDB_V2,
                    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-2025-08-24 13:59:58.407030+00:00",
                ),
                (
                    AdapterGroup.AG_NEWS,
                    "llama3_1b_lora_ag_news-ag_news_random_10__oa-0-llama3_1b_lora_ag_news-ag_news_random-2025-08-24 14:04:43.939304+00:00",
                ),
            ],
        ):
            if executor:
                jobs.append(
                    executor.submit(
                        train_meta_classifier,
                        PCAMetaClassifierBasic(),
                        ToxicDatasetConfig(
                            adapter_group=adapter_group,
                            layers=[10],
                            use_only_attention=True,
                            is_merging=False,
                            encoder_config=PCAComposedLoraEncoderConfig(
                                pca_name,
                                layer_type=str(Llama3Layer.QUERY_ATTENTION),
                                top_k_rank=representation_size,
                            ),
                        ),
                        DeepEncoderOneLayerConfig.default(
                            representation_size,
                        ),
                    ),
                )
            else:
                train_meta_classifier(
                    PCAMetaClassifierBasic(),
                    ToxicDatasetConfig(
                        adapter_group=adapter_group,
                        layers=[10],
                        use_only_attention=True,
                        is_merging=False,
                        encoder_config=PCAComposedLoraEncoderConfig(
                            pca_name,
                            layer_type=str(Llama3Layer.QUERY_ATTENTION),
                            top_k_rank=representation_size,
                        ),
                    ),
                    DeepEncoderOneLayerConfig.default(
                        representation_size,
                    ),
                )

    return jobs
