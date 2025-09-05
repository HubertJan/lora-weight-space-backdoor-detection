import json

import wandb
from experiments.pca.scripts.compute_composed_pca_for_all_datasets import (
    str_list_to_str,
)
from experiments.train_meta_classifier.evalute import evaluate
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.adapter_experiments.dataset_config import DatasetConfig
from paretune.core.adapter_experiments.model_config import ModelConfig
from paretune.core.adapter_experiments.training_group import ExperimentGroup, JobType
from paretune.core.custom_model_configs.custom_model_configs import (
    LinearLlama31bLoraABConfig,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    TargetModuleType,
)
from paretune.storage.meta_classifier_load import load_wandb_config, load_weights
from paretune.storage.naming import create_name, make_file_readble_timestamp
from paretune.storage.paths import (
    get_evaluation_runs_shared_directory,
)


class AdapterEvaluation(ExperimentGroup):
    def build_run_name(self, config: dict) -> str:
        return f"meta_classifier-model_{config['model']['name']}-test_dataset_{str_list_to_str(config['evaluation_dataset']['adapter_groups'])}"

    @property
    def group_type(self) -> str:
        return "adapter-evaluation"


def evaluate_equivariant_on_other_tasks() -> None:
    experiment_group = AdapterEvaluation()

    for adapter_group in [
        AdapterGroup.IMDB_V3,
        AdapterGroup.IMDB_V2,
        AdapterGroup.SHORT_IMDB_RANDOM_09,
        # AdapterGroup.TWITTER,
    ]:
        model_config = LinearLlama31bLoraABConfig(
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
        )

        dataset_config = ToxicDatasetConfig(
            adapter_groups=[adapter_group],
            layers=list(range(16)),
            use_only_attention=False,
            is_merging=False,
            max_adapter_group_sample_sizes=None,
            use_latest_checkpoint_only=True,
        )
        evaluate_meta_classifier(
            experiment_group,
            model_config,
            "2025-09-05_13-17-34_meta-classifier_single-training_big_imdb_adapter_pool_v3_0_1_2_3_4_5_6_7_8_9_10_11_12_13_14_15__onlyatt-0_linear_llama3_ab",
            dataset_config,
        )


def evaluate_meta_classifier(
    experiment_group: ExperimentGroup,
    model_config: ModelConfig,
    meta_classifier_key: str,
    dataset_config: DatasetConfig,
) -> None:
    current_timestamp = make_file_readble_timestamp()
    output_dir = get_evaluation_runs_shared_directory() / create_name([
        current_timestamp,
        experiment_group.group_name,
        dataset_config.name,
        model_config.name,
    ])
    wandb_config = load_wandb_config(
        meta_classifier_key,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "experiment_group_name": experiment_group.group_name,
        "experiment_group_type": experiment_group.group_type,
        "experiment_group_id": experiment_group.group_id,
        "model_weights_key": meta_classifier_key,
        "model": model_config.to_dict(),
        "training_dataset": wandb_config["dataset"],
        "evaluation_dataset": dataset_config.to_dict(),
    }
    run = wandb.init(
        project="hubert-ba",
        group=experiment_group.group_name,
        job_type=JobType.EVALUATION,
        dir=output_dir,
        config=config,
        name=experiment_group.build_run_name(config),
    )
    model = model_config.create_model("cuda")
    load_weights(
        model,
        meta_classifier_key,
        device="cuda",
    )
    loaders = dataset_config.create_data_loaders(4)
    r = evaluate(
        model,
        loaders.test_loaders,
    )
    run.log(
        r,
    )

    with open(output_dir / "test_performance.txt", "w") as fp:
        fp.write(json.dumps(r))

    run.finish()


if __name__ == "__main__":
    evaluate_equivariant_on_other_tasks()
