from enum import StrEnum

import numpy as np
import torch


class ProjectionType(StrEnum):
    GAUSSIAN = "gaussian"
    SPARSE = "sparse"


def create_projection_matrix(
    target_dim: int,
    input_dim: int,
    projection_type: ProjectionType = ProjectionType.GAUSSIAN,
    sparse_density: float = 0.0001,
    device: str = "cuda",
    rng: np.random.RandomState | None = None,
) -> torch.Tensor:
    if rng is None:
        rng = np.random.RandomState()

    match projection_type:
        case ProjectionType.GAUSSIAN:
            projection_matrix = rng.normal(
                0,
                1 / np.sqrt(target_dim),
                (target_dim, input_dim),
            ).astype(np.float32)
        case ProjectionType.SPARSE:
            prob_values = [
                (1 - sparse_density) / 2,
                sparse_density,
                (1 - sparse_density) / 2,
            ]

            choices = rng.choice(
                [-1, 0, 1],
                size=(target_dim, input_dim),
                p=prob_values,
            )

            scale = np.sqrt(1 / (sparse_density * target_dim))
            projection_matrix = (choices * scale).astype(np.float32)

    return torch.from_numpy(projection_matrix).to(device)
