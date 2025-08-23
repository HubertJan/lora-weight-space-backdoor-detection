import torch

from experiments.train_meta_classifier.lora_gl_dataset import (
    apply_invertable_matrix,
    is_close_enough,
    random_invertible_matrix_pair,
)
from paretune.applications.adapter_checkpoints.adapter_checkpoints import (
    load_all_imdb_adapter_pool_v3_samples,
)
from paretune.core.custom_adapter_datasets.datasets import ToxicLoraAdapterDataset
from paretune.core.experiments.adapter_datasets.weight_name_utils import LoraType
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3Layer

samples = load_all_imdb_adapter_pool_v3_samples()


def invert_only_q_attention(x: dict[str, dict[LoraType, torch.Tensor]]):
    xQ = x[Llama3Layer.QUERY_ATTENTION]
    t = random_invertible_matrix_pair(16)
    xQ_a, xQ_b = apply_invertable_matrix(xQ, t)
    x[Llama3Layer.QUERY_ATTENTION][LoraType.A] = xQ_a
    x[Llama3Layer.QUERY_ATTENTION][LoraType.B] = xQ_b
    return x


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

for original, gl in zip(default_dataset, gl_dataset, strict=False):  # type: ignore  # noqa: PGH003
    original_a = original[0][Llama3Layer.QUERY_ATTENTION][LoraType.A]
    original_b = original[0][Llama3Layer.QUERY_ATTENTION][LoraType.B]
    original_full = original_b @ original_a
    gl_a = gl[0][Llama3Layer.QUERY_ATTENTION][LoraType.A]
    gl_b = gl[0][Llama3Layer.QUERY_ATTENTION][LoraType.B]
    gl_full = gl_b @ gl_a
    assert is_close_enough(original_full, gl_full)
print("All close enough")
