import torch

from experiments.train_meta_classifier.gl.gl_operations import (
    InvertableMatrix,
    apply_invertable_matrix_to_lora,
    random_invertable_matrix_pair,
)
from experiments.train_meta_classifier.gl.random_per_sample import (
    per_list_generator,
)
from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3Layer


def apply_gl(
    gl_transformation: InvertableMatrix,
    idx: int,
    lora_weights: dict[str, dict[LoraType, torch.Tensor]],
    seed: int,
) -> dict[str, dict[LoraType, torch.Tensor]]:
    generator = per_list_generator(seed, [idx, 0])
    gl_matrices = random_invertable_matrix_pair(
        16,
        gl_transformation,
        generator=generator,
    )
    xQ = lora_weights[Llama3Layer.QUERY_ATTENTION]
    xQ_a, xQ_b = apply_invertable_matrix_to_lora(
        xQ,
        gl_matrices,
    )
    lora_weights[Llama3Layer.QUERY_ATTENTION][LoraType.A] = xQ_a
    lora_weights[Llama3Layer.QUERY_ATTENTION][LoraType.B] = xQ_b
    return lora_weights
