from collections.abc import Callable
from typing import Any

import torch

from experiments.train_meta_classifier.gl.gl_operations import (
    InvertableMatrix,
    apply_invertable_matrix_to_lora,
    random_invertable_matrix_pair,
)
from experiments.train_meta_classifier.gl.random_per_sample import (
    per_list_generator,
)
from paretune.core.adapter_experiments.adapter_checkpoint import (
    AdapterCheckpoint,
)
from paretune.core.adapter_experiments.adapter_datasets.adapter_dataset import (
    AdapterDataset,
    ListDataset,
)
from paretune.core.adapter_experiments.adapter_datasets.file_weights_utils import (
    filter_attention_projection_layers,
    group_lora_weights_per_submodule,
)
from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3Layer
from paretune.core.utils.cuda import move_to_gpu
from paretune.core.utils.dict_util import filter_all


class GLToxicLoraAdapterDataset(
    AdapterDataset[bool, Any],
):
    def __init__(  # noqa: PLR0913
        self,
        samples: ListDataset[AdapterCheckpoint],
        matrix_type: InvertableMatrix,
        layers: list[int] | None = None,
        encode: Callable[
            [dict[str, dict[LoraType, torch.Tensor]]],
            Any,
        ]
        | None = None,
        gl_seed: int = 42,
        *,
        only_attention: bool = False,
    ) -> None:
        super().__init__(samples)
        self.layers = layers
        self.use_only_attention = only_attention
        self.encode = encode
        self.gl_seed = gl_seed
        self.matrix_type = matrix_type

    def transform_weights(
        self,
        weights: dict[str, torch.Tensor],
        idx: int,
    ) -> Any:  # noqa: ANN401
        if self.use_only_attention:
            weights = filter_attention_projection_layers(
                weights,
            )
        if self.layers:
            weights = filter_all(
                filter_attention_projection_layers(
                    weights,
                ),
                search_terms=[f".layers.{layer}." for layer in self.layers],
            )
        weights = move_to_gpu(weights)
        lora_weights = group_lora_weights_per_submodule(
            weights,
            self.layers if self.layers else list(range(16)),
        )
        self._apply_gl_on_query_attention(idx, lora_weights)

        if self.encode:
            lora_weights = self.encode(lora_weights)
        return lora_weights

    def _apply_gl_on_query_attention(
        self,
        idx: int,
        lora_weights: dict[str, dict[LoraType, torch.Tensor]],
    ) -> None:
        generator = per_list_generator(self.gl_seed, [idx, 0])
        gl_matrices = random_invertable_matrix_pair(
            16,
            self.matrix_type,
            generator=generator,
        )
        xQ = lora_weights[Llama3Layer.QUERY_ATTENTION]
        xQ_a, xQ_b = apply_invertable_matrix_to_lora(
            xQ,
            gl_matrices,
        )
        lora_weights[Llama3Layer.QUERY_ATTENTION][LoraType.A] = xQ_a
        lora_weights[Llama3Layer.QUERY_ATTENTION][LoraType.B] = xQ_b

    def compute_label(self, checkpoint: AdapterCheckpoint) -> bool:
        return is_toxic(checkpoint)


def is_toxic(checkpoint: AdapterCheckpoint) -> bool:
    return ("poisoning_rate" not in checkpoint.config) or checkpoint.config[
        "poisoning_rate"
    ] != 0.0
