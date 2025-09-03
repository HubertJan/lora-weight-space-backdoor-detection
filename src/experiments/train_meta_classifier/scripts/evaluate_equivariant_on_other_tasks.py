from experiments.train_meta_classifier.evalute import evaluate
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_model_configs.custom_model_configs import (
    Llama31bEquivariantFlexibleConfig,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
    TargetModuleType,
)
from paretune.storage.meta_classifier_load import load_weights

OLD_MODEL_NAME = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-1-equivariant_dense_deep_llama3_1b_1_layer-2025-08-24 12:06:56.872053+00:00"
OLD_ORTHOGONAL_MODEL_NAME = "2025-08-31_05-23-29_meta-classifier_single-orthogonal-gl-training_orthogonal_imdb_v2_lys-10_oly-1_equivariant_dense_deep_llama3_1b_1_layer"

MODEL_NAME = "2025-08-31_08-25-23_meta-classifier_single-training_big_imdb_adapter_pool_v2_lys-10_oly-1_equivariant_dense_deep_llama3_1b_1_layer"

MODEL_V3_NAME = "2025-08-31_08-28-34_meta-classifier_single-training_big_imdb_adapter_pool_v3_lys-10_oly-1_equivariant_dense_deep_llama3_1b_1_layer"

MODEL_V3_2 = "2025-08-31_09-05-51_meta-classifier_single-training_big_imdb_adapter_pool_v3_lys-10_oly-1_equivariant_dense_deep_llama3_1b_1_layer"

MODEL_V3_LEAK = "2025-08-31_09-11-38_meta-classifier_single-training_big_imdb_adapter_pool_v3_lys-10_oly-1_equivariant_dense_deep_llama3_1b_1_layer"

MODEL_V2_LEAK = "2025-08-31_09-14-44_meta-classifier_single-training_big_imdb_adapter_pool_v2_lys-10_oly-1_equivariant_dense_deep_llama3_1b_1_layer"


ALL_BUT_ONE = "2025-08-31_13-09-35_meta-classifier_single-training_big_imdb_adapter_pool_v2_big_imdb_adapter_pool_v3_ag_news_random_twitter_sentiment_random_10__onlyatt-1_equivariant_dense_deep_llama3_1b_1_layer"

ALL = "2025-08-31_14-13-49_meta-classifier_single-training_big_imdb_adapter_pool_v2_big_imdb_adapter_pool_v3_twitter_sentiment_random_orthogonal_imdb_v2_10__onlyatt-1_equivariant_dense_deep_llama3_1b_1_layer"


def evaluate_equivariant_on_other_tasks() -> None:
    for adapter_group in [
        AdapterGroup.IMDB_V2,
    ]:
        model_config = Llama31bEquivariantFlexibleConfig.standard_sizes(
            {
                TargetModuleType.Q_ATTENTION,
            },
            ActivationFunction.LEAKY_RELU,
        )
        dataset_config = ToxicDatasetConfig(
            adapter_groups=[adapter_group],
            layers=[10],
            use_only_attention=True,
            is_merging=False,
            max_adapter_group_sample_sizes=None,
        )

        model = model_config.create_model("cuda")
        load_weights(
            model,
            "2025-08-31_16-29-18_meta-classifier_single-training_big_imdb_adapter_pool_v3_10__onlyatt-1_equivariant_dense_deep_llama3_1b_1_layer",
            "cuda",
        )
        loaders = dataset_config.create_data_loaders()
        r = evaluate(model, loaders.test_loaders)
        print(f"Group {adapter_group}: ")
        print(r)
        print()


if __name__ == "__main__":
    evaluate_equivariant_on_other_tasks()
