from enum import StrEnum

import torch

from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)


def apply_invertable_matrix_to_lora(
    x: dict[LoraType, torch.Tensor],
    transform: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    a = x[LoraType.A]
    b = x[LoraType.B]

    return (transform[0] @ a), b @ transform[1]


class InvertableMatrix(StrEnum):
    GENERAL = "general"
    PERMUTATION = "permutation"
    ORTHOGONAL = "orthogonal"
    SCALING = "scaling"


def random_invertable_matrix_pair(
    n: int,
    matrix_type: InvertableMatrix,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    match matrix_type:
        case InvertableMatrix.GENERAL:
            return random_general_invertable_matrix_pair(
                n,
                generator=generator,
            )
        case InvertableMatrix.PERMUTATION:
            return random_permutation_matrix_pair(
                n,
                generator=generator,
            )
        case InvertableMatrix.ORTHOGONAL:
            return random_orthogonal_matrix_pair(
                n,
                generator=generator,
            )
        case InvertableMatrix.SCALING:
            return random_scaling_matrix_pair(
                n,
                generator=generator,
            )


def random_general_invertable_matrix_pair(
    n: int,
    generator: torch.Generator | None = None,
    scale: float = 0.5,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if n <= 0:
        msg = "n must be positive"
        raise ValueError(msg)

    U, U_inv = random_orthogonal_matrix_pair(
        n,
        device=device,
        dtype=dtype,
        generator=generator,
    )
    V, V_inv = random_orthogonal_matrix_pair(
        n,
        device=device,
        dtype=dtype,
        generator=generator,
    )

    S, S_inv = random_scaling_matrix_pair(
        n,
        scale=scale,
        device=device,
        dtype=dtype,
        generator=generator,
    )

    A = U @ S @ V_inv
    A_inv = V @ S_inv @ U_inv

    return A, A_inv


def random_permutation_matrix_pair(
    n: int,
    generator: torch.Generator | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if n <= 0:
        msg = "n must be a positive integer."
        raise ValueError(msg)

    perm = torch.randperm(n, device=device, generator=generator)
    P = torch.eye(n, device=device, dtype=dtype)[perm]
    P_inv = P.transpose(-1, -2)
    return P, P_inv


def random_orthogonal_matrix_pair(
    n: int,
    generator: torch.Generator | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    A = torch.randn(
        (n, n),
        device=device,
        dtype=dtype,
        generator=generator,
    )
    Q, R = torch.linalg.qr(A)

    # Fix signs so distribution is uniform over O(n)
    d = torch.sign(torch.diag(R))
    d[d == 0] = 1
    Q = Q @ torch.diag(d)

    return Q, Q.T


def random_scaling_matrix_pair(
    n: int,
    scale: float = 0.5,
    generator: torch.Generator | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    diag = torch.exp(
        torch.randn(n, device=device, dtype=dtype, generator=generator) * scale,
    )
    S = torch.diag(diag)
    S_inv = torch.diag(1.0 / diag)

    return S, S_inv


def is_close_enough(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.allclose(a, b, rtol=1e-5, atol=1e-8)
