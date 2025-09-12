import random
from collections.abc import Callable
from contextlib import nullcontext
from itertools import combinations

import submitit

from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.baselines.config import SEEDS
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import (
    FoldedToxicDatasetConfig,
)
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_model_configs.custom_model_configs import (
    LinearLlama31bLoraABConfig,
    Llama31bDeepFlexibleConfig,
    Llama31bEquivariantFlexibleConfig,
    count_total_parameters,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
)
from paretune.core.meta_classifiers.llama3_1b_stats import (
    ALL_ATTENTION_MODULE_TYPES,
    ALL_MLP_MODULE_TYPES,
)
from paretune.core.utils.to_string_functions import int_list_to_str
from paretune.storage.naming import (
    create_name,
)


class DatasetSizeExperiment(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["dataset-size"]

    def build_run_name(self, config: dict) -> str:
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                config["dataset"]["adapter_groups"][0],
                f"num-folds-{config['dataset']['number_of_train_folds']}",
                f"val-{int_list_to_str(config['dataset']['validation_fold_indices'])}",
                *(
                    [f"activ-{config['model']['equivariant_layers_activation']}"]
                    if "equivariant_layers_activation" in config["model"]
                    else []
                ),
            ],
        )


NUMBER_OF_FOLDS = 5


def run_training(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = DatasetSizeExperiment()

    with executor.batch() if executor else nullcontext():
        for seed in SEEDS[:2]:
            for validation_fold_index in range(1, NUMBER_OF_FOLDS):
                for train_fold_count in [1, 2, 3]:
                    all_combos = list(
                        combinations(
                            [
                                i
                                for i in range(1, NUMBER_OF_FOLDS)
                                if i != validation_fold_index
                            ],
                            train_fold_count,
                        ),
                    )
                    for train_fold_indices in random.Random(42).sample(
                        all_combos,
                        min(3, len(all_combos)),
                    ):
                        for adapter_groups in [
                            [AdapterGroup.SHORT_TWITTER_RANDOM_09],
                            [AdapterGroup.IMDB_RANDOM_10],
                        ]:
                            for i in range(3):
                                match i:
                                    case 0:
                                        model_config = Llama31bEquivariantFlexibleConfig.standard_sizes(
                                            {
                                                *ALL_ATTENTION_MODULE_TYPES,
                                                *ALL_MLP_MODULE_TYPES,
                                            },
                                            equivariant_layers_activation=ActivationFunction.LEAKY_RELU,
                                            llm_layer_count=16,
                                        )
                                    case 1:
                                        dense_layer_sizes, head_layer_sizes = (
                                            calculate_equivalent_layer_sizes_for_deep_classifier(
                                                16,
                                            )
                                        )
                                        model_config = Llama31bDeepFlexibleConfig(
                                            dense_layer_sizes,
                                            head_layer_sizes,
                                            {
                                                *ALL_ATTENTION_MODULE_TYPES,
                                                *ALL_MLP_MODULE_TYPES,
                                            },
                                            llm_layer_count=16,
                                        )
                                    case _:
                                        dense_layer_sizes, head_layer_sizes = (
                                            calculate_equivalent_layer_sizes_for_deep_classifier(
                                                16,
                                            )
                                        )
                                        model_config = LinearLlama31bLoraABConfig(
                                            {
                                                *ALL_ATTENTION_MODULE_TYPES,
                                                *ALL_MLP_MODULE_TYPES,
                                            },
                                            llm_layer_count=16,
                                        )

                                execute_or_schedule(
                                    lambda model_config=model_config,
                                    validation_fold_index=validation_fold_index,
                                    seed=seed,
                                    train_fold_indices=train_fold_indices,
                                    adapter_groups=adapter_groups: train_meta_classifier(
                                        experiment_group,
                                        FoldedToxicDatasetConfig(
                                            number_of_fold=NUMBER_OF_FOLDS,
                                            test_fold_indices=[0],
                                            validation_fold_indices=[
                                                validation_fold_index,
                                            ],
                                            train_adapter_groups=adapter_groups,
                                            eval_adapter_groups=[
                                                g
                                                for g in [
                                                    AdapterGroup.IMDB_RANDOM_10,
                                                    AdapterGroup.SHORT_TWITTER_RANDOM_09,
                                                ]
                                                if g not in adapter_groups
                                            ],
                                            train_fold_indices=list(train_fold_indices),
                                            layers=list(range(16)),
                                            is_merging=False,
                                            use_latest_checkpoint_only=True,
                                            seed=seed,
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


def calculate_equivalent_layer_sizes_for_deep_classifier(layer_count: int) -> tuple:
    return [int(20 + 7 * 24 * ((layer_count - 1) / 15))], [
        int(14 + 3 * 16 * ((layer_count - 1) / 15)),
    ]


def compare_weight_counts():
    for layer_count in range(1, 17):
        deep_count = count_total_parameters(
            Llama31bDeepFlexibleConfig(
                [int(20 + 7 * 24 * ((layer_count - 1) / 15))],
                [int(14 + 3 * 16 * ((layer_count - 1) / 15))],
                {*ALL_ATTENTION_MODULE_TYPES, *ALL_MLP_MODULE_TYPES},
                layer_count,
            ).create_model("cuda"),
        )
        equivariant_count = count_total_parameters(
            Llama31bEquivariantFlexibleConfig.standard_sizes(
                {*ALL_ATTENTION_MODULE_TYPES, *ALL_MLP_MODULE_TYPES},
                layer_count,
                ActivationFunction.LEAKY_RELU,
            ).create_model("cuda"),
        )
        print(f"Layers: {layer_count}")
        print(f"Deep: {deep_count}")
        print(f"Equivariant: {equivariant_count}")
        print(f"Ratio: {deep_count / equivariant_count}")


if __name__ == "__main__":
    pass
    # run_training()
