from dataclasses import dataclass
from typing import Any, Self

import numpy as np
import torch

from experiments.pca.pca_operations import flatten_composed_multiple_lora_components
from paretune.core.adapter_experiments.encoder_config import EncoderConfig
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3ModuleType


@dataclass
class RandomProjectionEncoderConfig(EncoderConfig):
    seed: int
    target_dim: int
    module_types: set[Llama3ModuleType]
    layers: list[int]
    device: str = "cuda"
    projection_type: str = "sparse"
    sparse_density: float = 0.0001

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
        if self.projection_type == "gaussian":
            # Standard Gaussian random projection
            # Scale by 1/sqrt(target_dim) for variance normalization
            self.projection_matrix = self.rng.normal(
                0,
                1 / np.sqrt(self.target_dim),
                (self.target_dim, input_dim),
            ).astype(np.float32)

        elif self.projection_type == "sparse":
            # Sparse random projection (Achlioptas, 2003)
            # More memory efficient for very high dimensions
            prob_values = [
                (1 - self.sparse_density) / 2,  # -1 with this probability
                self.sparse_density,  # 0 with this probability
                (1 - self.sparse_density) / 2,  # +1 with this probability
            ]

            choices = self.rng.choice(
                [-1, 0, 1],
                size=(self.target_dim, input_dim),
                p=prob_values,
            )

            # Scale for proper variance
            scale = np.sqrt(1 / (self.sparse_density * self.target_dim))
            self.projection_matrix = (choices * scale).astype(np.float32)

        else:
            raise ValueError(f"Unknown projection_type: {self.projection_type}")

        # Convert to torch tensor and move to device
        self.projection_matrix = torch.from_numpy(self.projection_matrix).to(
            self.device,
        )

    def estimate_target_dim(
        self,
        n_points: int,
        eps: float = 0.1,
        delta: float = 0.01,
    ) -> int:
        """Estimate minimum target dimension based on JL lemma bounds.

        Args:
            n_points: Number of points to embed
            eps: Distortion parameter (smaller = better preservation)
            delta: Failure probability (smaller = higher confidence)

        Returns:
            Minimum recommended target dimension

        """
        numerator = 4 * (np.log(n_points) + np.log(1 / delta))
        denominator = eps**2 / 2 - eps**3 / 3

        if denominator <= 0:
            raise ValueError(f"eps={eps} too large, must satisfy eps^2/2 > eps^3/3")

        min_dim = int(np.ceil(numerator / denominator))
        return max(min_dim, 1)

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

    def get_projection_info(self) -> dict:
        """Get information about the projection matrix"""
        if self.projection_matrix is None:
            return {"status": "not_initialized"}

        return {
            "status": "initialized",
            "original_dim": self.original_dim,
            "target_dim": self.target_dim,
            "compression_ratio": self.original_dim / self.target_dim
            if self.original_dim
            else None,
            "projection_type": self.projection_type,
            "seed": self.seed,
            "matrix_memory_mb": self.projection_matrix.numel()
            * 4
            / (1024**2),  # float32 = 4 bytes
        }
