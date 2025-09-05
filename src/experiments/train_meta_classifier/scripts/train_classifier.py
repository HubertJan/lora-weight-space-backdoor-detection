from collections.abc import Callable

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_model_configs.custom_model_configs import (
    LinearLlama31bLoraABConfig,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    TargetModuleType,
)
from paretune.storage.naming import (
    create_name,
    make_file_readble_timestamp,
)
from paretune.storage.trained_resource import TrainedResource


class SingleTraining(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["single-training"]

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

    def filter_adapters(trained_resources: TrainedResource):
        config = trained_resources.load_config()
        return config["epochs"] != 4 or len(config["selected_shards"]) != 8

    execute_or_schedule(
        lambda: train_meta_classifier(
            experiment_group,
            ToxicDatasetConfig(
                adapter_groups=[
                    AdapterGroup.IMDB_V3,
                ],
                max_adapter_group_sample_sizes=[
                    None,
                ],
                layers=list(range(16)),
                use_only_attention=False,
                is_merging=False,
                use_latest_checkpoint_only=True,
                # filter_func=filter_adapters,
            ),
            LinearLlama31bLoraABConfig(
                {
                    TargetModuleType.Q_ATTENTION,
                    TargetModuleType.O_ATTENTION,
                    TargetModuleType.K_ATTENTION,
                    TargetModuleType.V_ATTENTION,
                    TargetModuleType.UP_MLP,
                    TargetModuleType.DOWN_MLP,
                    TargetModuleType.GATE_MLP,
                },
                llm_layer_count=16,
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
