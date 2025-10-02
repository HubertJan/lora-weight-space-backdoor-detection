from experiments.train_meta_classifier.scripts.train_linear_classifier import (
    LinearLlama31bLoraABOneLayerQueryAttentionConfig,
)
from paretune.storage.meta_classifier_load import load_weights

config = LinearLlama31bLoraABOneLayerQueryAttentionConfig()

model = config.create_model("cuda")

load_weights(
    model,
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-linear_llama3_ab_1b_1_layer-2025-08-23 15:18:18.344922+00:00",
    "cuda",
)
