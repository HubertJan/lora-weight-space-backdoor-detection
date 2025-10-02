from collections.abc import Callable
from contextlib import nullcontext

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import (
    FoldedToxicDatasetConfig,
)
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_adapter_datasets.svd_encoder.svd_encoder_config import (
    SVDEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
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
        return ["single-training-test"]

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

    with executor.batch() if executor else nullcontext():
        for adapter_groups in [
            [AdapterGroup.IMDB_V2],
            # [AdapterGroup.SHORT_IMDB_RANDOM_09],
            # [AdapterGroup.SHORT_IMDB_RANDOM_09, AdapterGroup.IMDB_V2],
            # [AdapterGroup.SHORT_IMDB_RANDOM_09, AdapterGroup.IMDB_V3],
            # [AdapterGroup.IMDB_V2, AdapterGroup.IMDB_V3],
            # [AdapterGroup.IMDB_V3],
        ]:
            execute_or_schedule(
                lambda adapter_groups=adapter_groups: train_meta_classifier(
                    experiment_group,
                    FoldedToxicDatasetConfig(
                        number_of_fold=10,
                        test_fold_indices=[0],
                        validation_fold_indices=[1],
                        train_adapter_groups=adapter_groups,
                        eval_adapter_groups=[
                            g
                            for g in [
                                AdapterGroup.IMDB_V2,
                                AdapterGroup.IMDB_V3,
                                AdapterGroup.SHORT_IMDB_RANDOM_09,
                            ]
                            if g not in adapter_groups
                        ],
                        layers=[9],
                        is_merging=False,
                        use_latest_checkpoint_only=True,
                        encoder_config=SVDEncoderConfig(
                            rank=16,
                            module_types={
                                Llama3ModuleType.QUERY_ATTENTION,
                                Llama3ModuleType.OUTPUT_ATTENTION,
                                Llama3ModuleType.KEY_ATTENTION,
                                Llama3ModuleType.VALUE_ATTENTION,
                                Llama3ModuleType.UP_MLP,
                                Llama3ModuleType.DOWN_MLP,
                                Llama3ModuleType.GATE_MLP,
                            },
                        ),
                    ),
                    DeepEncoderConfig.default(
                        encoder_representation_size=7 * 16,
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
    run_training()
