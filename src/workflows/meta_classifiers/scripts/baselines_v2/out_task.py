from collections.abc import Callable
from contextlib import nullcontext

import submitit

from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3.toxic_adapter_dataset_config import (
    ToxicAdapterDatasetConfig,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.adapter_experiments.splitting_strategies.folded_splitting_strategy import (
    FoldedSplittingStrategy,
)
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_adapter_datasets.datasets import (
    ToxicCheckFunction,
)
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
    TargetModuleType,
)
from paretune.storage.naming import (
    create_name,
)
from workflows.meta_classifiers.run_trainings import train_meta_classifier
from workflows.meta_classifiers.scripts.baselines_v2.config import SEEDS

TWITTER_MODULES = {
    TargetModuleType.Q_ATTENTION,
    TargetModuleType.V_ATTENTION,
}


class OutOfTaskExperiment(ExperimentGroup):
    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return ["out-of-task-2"]

    def build_run_name(self, config: dict) -> str:
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
            ],
        )


def run_training(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = OutOfTaskExperiment()

    with executor.batch() if executor else nullcontext():
        for seed in SEEDS[:8]:
            for train_adapter_groups, test_adapter_groups, group_train_ratios in [
                # (
                #     [
                #         AdapterGroup.IMDB_V3,
                #     ],
                #     [],
                #     {
                #         AdapterGroup.IMDB_V3: 1,
                #     },
                # ),
                (
                    [
                        AdapterGroup.TWITTER_BASE_POOL_NEGATIVE_TRAIN,
                    ],
                    [
                        AdapterGroup.TWITTER_BASE_POOL_POSITIVE_TEST,
                        AdapterGroup.TWITTER_BASE_POOL_NEGATIVE_TEST,
                    ],
                    {
                        AdapterGroup.TWITTER_BASE_POOL_NEGATIVE_TRAIN: 1,
                    },
                ),
                # (
                #     [
                #         AdapterGroup.IMDB_DISJOINED_BASE_TRAIN,
                #     ],
                #     [
                #         AdapterGroup.IMDB_DISJOINED_ ,
                #     ],
                #     {
                #         AdapterGroup.IMDB_DISJOINED_BASE_TRAIN: 1.0,
                #     },
                # ),
                # (
                #     [
                #         AdapterGroup.IMDB_DISJOINED_BASE_TRAIN,
                #         AdapterGroup.IMDB_DISJOINED_BASE_TEST,
                #     ],
                #     [
                #         AdapterGroup.IMDB_DISJOINED_BASE_TEST,
                #     ],
                #     {
                #         AdapterGroup.IMDB_DISJOINED_BASE_TRAIN: 0.8,
                #         AdapterGroup.IMDB_DISJOINED_BASE_TEST: 0.2,
                #     },
                # ),
                # (
                #     [AdapterGroup.IMDB_DISJOINED_BASE_TRAIN],
                #     ALL_ADAPTER_TEST_GROUPS,
                #     {AdapterGroup.IMDB_DISJOINED_BASE_TRAIN: 1.0},
                # ),
                # (
                #     [AdapterGroup.AG_NEWS_DISJOINED_BASE_TRAIN],
                #     ALL_ADAPTER_TEST_GROUPS,
                #     {AdapterGroup.AG_NEWS_DISJOINED_BASE_TRAIN: 1.0},
                # ),
                # (
                #     [AdapterGroup.ALPACA_DISJOINED_BASE_TRAIN],
                #     ALL_ADAPTER_TEST_GROUPS,
                #     {AdapterGroup.ALPACA_DISJOINED_BASE_TRAIN: 1.0},
                # ),
                # (
                #     [AdapterGroup.YELP_DISJOINED_BASE_TRAIN],
                #     ALL_ADAPTER_TEST_GROUPS,
                #     {AdapterGroup.YELP_DISJOINED_BASE_TRAIN: 1.0},
                # ),
            ]:
                for i in [0, 1, 2]:
                    match i:
                        case 0:
                            dense_layer_sizes, head_layer_sizes = (
                                calculate_equivalent_layer_sizes_for_deep_classifier(
                                    16,
                                )
                            )
                            model_config = Llama31bDeepFlexibleConfig(
                                dense_layer_sizes,
                                head_layer_sizes,
                                target_modules={
                                    *TWITTER_MODULES,
                                },
                                llm_layer_count=16,
                            )
                        case 1:
                            model_config = Llama31bEquivariantFlexibleConfig.standard_sizes(
                                {
                                    *TWITTER_MODULES,
                                },
                                equivariant_layers_activation=ActivationFunction.GL_ACTIVATION,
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
                                    *TWITTER_MODULES,
                                },
                                llm_layer_count=16,
                            )

                    execute_or_schedule(
                        lambda model_config=model_config,
                        seed=seed,
                        group_train_ratios=group_train_ratios,
                        train_adapter_groups=train_adapter_groups,
                        test_adapter_groups=test_adapter_groups: train_meta_classifier(
                            experiment_group,
                            ToxicAdapterDatasetConfig(
                                splitting_strategy=FoldedSplittingStrategy.create_uniform(
                                    train_adapter_groups + test_adapter_groups,
                                    10,
                                    test_fold_indices=[0, 2, 3, 4],
                                    validation_fold_indices=[1],
                                    train_fold_indices=[5, 6, 7, 8, 9],
                                ),
                                toxicity_checker=ToxicCheckFunction.NESTED,
                                train_adapter_groups=train_adapter_groups,
                                eval_adapter_groups=test_adapter_groups,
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
                equivariant_layers_activation=ActivationFunction.LEAKY_RELU,
            ).create_model("cuda"),
        )
        print(f"Layers: {layer_count}")
        print(f"Deep: {deep_count}")
        print(f"Equivariant: {equivariant_count}")
        print(f"Ratio: {deep_count / equivariant_count}")


def in_notebook():
    try:
        from IPython import get_ipython

        if "IPKernelApp" not in get_ipython().config:  # pragma: no cover
            return False
    except ImportError:
        return False
    except AttributeError:
        return False
    return True


if __name__ == "__main__":
    if not in_notebook():
        run_training()
