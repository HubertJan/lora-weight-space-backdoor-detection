from experiments.train_meta_classifier.evalute import evaluate
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_adapter_datasets.pca_encoder.pca_lora_encoder_config import (
    PCAComposedLoraEncoderConfig,
)
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderOneLayerConfig,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType
from paretune.storage.meta_classifier_load import load_weights

PCA_NAME = "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2-2025-08-24 13:59:58.407030+00:00"

REPRESENTATION_SIZE = 576


def evaluate_pca_on_other_tasks() -> None:
    for adapter_group in [
        AdapterGroup.IMDB_V2,
        AdapterGroup.IMDB_V3,
    ]:
        model_config = DeepEncoderOneLayerConfig.default(
            REPRESENTATION_SIZE,
        )
        dataset_config = ToxicDatasetConfig(
            adapter_group=adapter_group,
            layers=[10],
            use_only_attention=True,
            is_merging=False,
            encoder_config=PCAComposedLoraEncoderConfig(
                PCA_NAME,
                layer_type=str(Llama3ModuleType.QUERY_ATTENTION),
                top_k_rank=REPRESENTATION_SIZE,
            ),
        )

        model = model_config.create_model("cuda")
        load_weights(
            model,
            "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-1-deep_encoder_dense_llama3_ab_1b_1_layer-2025-08-24 14:30:44.909408+00:00",
            "cuda",
        )
        loaders = dataset_config.create_data_loaders()
        r = evaluate(model, loaders.test_loaders)
        print(r)
        print()


if __name__ == "__main__":
    evaluate_pca_on_other_tasks()
