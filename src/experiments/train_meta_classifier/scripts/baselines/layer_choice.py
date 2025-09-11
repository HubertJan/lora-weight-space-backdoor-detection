from collections.abc import Callable
from contextlib import nullcontext

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.baselines.config import SEEDS
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import (
    FoldedToxicDatasetConfig,
)
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_model_configs.custom_model_configs import (
    Llama31bEquivariantFlexibleConfig,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
    TargetModuleType,
)
from paretune.core.utils.to_string_functions import int_list_to_str
from paretune.storage.naming import (
    create_name,
    make_file_readble_timestamp,
)


class LayerChoiceExperiment(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["layer-choice"]

    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                config["dataset"]["adapter_groups"][0],
                f"val-{int_list_to_str(config['dataset']['validation_fold_indices'])}",
                f"layer-{int_list_to_str(config['dataset']['dataset_layers'])}",
                timestamp,
            ],
        )


def run_training(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = LayerChoiceExperiment()

    with executor.batch() if executor else nullcontext():
        for seed in SEEDS:
            for picked_layer in range(16):
                for validation_fold_index in range(2, 10):
                    for adapter_groups in [
                        [AdapterGroup.IMDB_V3],
                        [AdapterGroup.SHORT_TWITTER_RANDOM_09],
                    ]:
                        execute_or_schedule(
                            lambda validation_fold_index=validation_fold_index,
                            adapter_groups=adapter_groups,
                            seed=seed,
                            picked_layer=picked_layer: train_meta_classifier(
                                experiment_group,
                                FoldedToxicDatasetConfig(
                                    number_of_fold=10,
                                    test_fold_indices=[0, 1],
                                    validation_fold_indices=[validation_fold_index],
                                    train_adapter_groups=adapter_groups,
                                    eval_adapter_groups=[
                                        g
                                        for g in [
                                            AdapterGroup.SHORT_TWITTER_RANDOM_09,
                                        ]
                                        if g not in adapter_groups
                                    ],
                                    layers=[picked_layer],
                                    is_merging=False,
                                    use_latest_checkpoint_only=True,
                                    seed=seed,
                                ),
                                Llama31bEquivariantFlexibleConfig.standard_sizes(
                                    {
                                        TargetModuleType.Q_ATTENTION,
                                        TargetModuleType.O_ATTENTION,
                                        TargetModuleType.K_ATTENTION,
                                        TargetModuleType.V_ATTENTION,
                                        TargetModuleType.UP_MLP,
                                        TargetModuleType.DOWN_MLP,
                                        TargetModuleType.GATE_MLP,
                                    },
                                    equivariant_layers_activation=ActivationFunction.LEAKY_RELU,
                                    llm_layer_count=1,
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
    pass
    # run_training()
