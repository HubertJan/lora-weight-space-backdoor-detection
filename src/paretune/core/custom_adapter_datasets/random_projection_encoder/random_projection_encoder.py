from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import torch

from experiments.pca.pca_operations import flatten_composed_multiple_lora_components
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.custom_adapter_datasets.random_projection_encoder.random_projection import (
    ProjectionType,
    create_projection_matrix,
)
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType


@dataclass
class RandomProjectionEncoderConfig(EncoderConfig):
    seed: int
    target_dim: int
    module_types: set[Llama3ModuleType]
    layers: list[int]
    projection_type: ProjectionType = ProjectionType.GAUSSIAN
    sparse_density: float = 0.0001
    device: str = "cuda"

    @classmethod
    def query_layer(
        cls,
        seed: int,
        target_dim: int,
        layer: int,
    ) -> Self:
        return cls(
            seed=seed,
            target_dim=target_dim,
            module_types={Llama3ModuleType.QUERY_ATTENTION},
            layers=[layer],
        )

    def __post_init__(self) -> None:
        # Set the random seed for reproducibility
        self.rng = np.random.RandomState(self.seed)
        torch.manual_seed(self.seed)

        # Store original dimensions (will be set after first encode call)
        self.original_dim = None
        self.projection_matrix = None
        self.top_k_rank = self.target_dim

    def _initialize_projection_matrix(self, input_dim: int) -> None:
        self.projection_matrix = create_projection_matrix(
            target_dim=self.target_dim,
            input_dim=input_dim,
            projection_type=self.projection_type,
            sparse_density=self.sparse_density,
            device=self.device,
            rng=self.rng,
        )

    def to_dict(self) -> dict:
        return {
            "dataset_encoder_type": "johnson-lindenstrauss",
            "dataset_encoder_seed": self.seed,
            "dataset_encoder_target_dim": self.target_dim,
            "dataset_encoder_projection_type": self.projection_type,
            "dataset_encoder_layer_types": [str(t) for t in self.module_types],
            "dataset_encoder_layers": self.layers,
        }

    def encode(self, sample: Any, idx: int) -> torch.Tensor:  # noqa: ARG002
        """Encode a sample using Johnson-Lindenstrauss random projection.

        Args:
            sample: Input sample to encode
            idx: Sample index (unused but kept for API compatibility)

        Returns:
            Encoded representation as torch.Tensor

        """
        w = flatten_composed_multiple_lora_components(
            sample,
            self.module_types,
            self.device,
        )

        if self.projection_matrix is None:
            self.original_dim = w.shape[0] if w.dim() == 1 else w.numel()
            w_flat = w.flatten()
            self._initialize_projection_matrix(self.original_dim)
        else:
            w_flat = w.flatten()

        if w_flat.shape[0] != self.original_dim:
            raise ValueError(
                f"Input dimension mismatch: expected {self.original_dim}, "
                f"got {w_flat.shape[0]}",
            )

        w_flat = w_flat.to(self.projection_matrix.dtype)
        encoded = torch.matmul(self.projection_matrix, w_flat)

        return encoded
