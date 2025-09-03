import torch
from torch.utils.data import DataLoader

from experiments.train_meta_classifier.evalute import evaluate
from experiments.train_meta_classifier.gl_operations import (
    apply_invertable_matrix,
    random_invertible_matrix_pair,
)
from experiments.train_meta_classifier.scripts.train_linear_classifier import (
    LinearLlama31bLoraABOneLayerQueryAttentionConfig,
)
from paretune.applications.adapter_checkpoints.adapter_checkpoints import (
    load_all_imdb_adapter_pool_v3_samples,
)
from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.custom_adapter_datasets.datasets import ToxicLoraAdapterDataset
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3Layer
from paretune.storage.meta_classifier_load import load_weights


def invert_only_q_attention(x: dict[str, dict[LoraType, torch.Tensor]]):
    xQ = x[Llama3Layer.QUERY_ATTENTION]
    t = random_invertible_matrix_pair(16)
    xQ_a, xQ_b = apply_invertable_matrix(xQ, t)
    x[Llama3Layer.QUERY_ATTENTION][LoraType.A] = xQ_a
    x[Llama3Layer.QUERY_ATTENTION][LoraType.B] = xQ_b
    return x


samples = load_all_imdb_adapter_pool_v3_samples()

gl_dataset = ToxicLoraAdapterDataset(
    samples,
    [10],
    only_attention=True,
    encode=invert_only_q_attention,
)

default_dataset = ToxicLoraAdapterDataset(
    samples,
    [10],
    only_attention=True,
)


loaders = {"default": DataLoader(default_dataset, 4), "gl": DataLoader(gl_dataset, 4)}


linear_model_config = LinearLlama31bLoraABOneLayerQueryAttentionConfig()

linear_model = linear_model_config.create_model("cuda")

load_weights(
    linear_model,
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-linear_llama3_ab_1b_1_layer-2025-08-23 15:18:18.344922+00:00",
    "cuda",
)


results = evaluate(linear_model, loaders)
print(results)
