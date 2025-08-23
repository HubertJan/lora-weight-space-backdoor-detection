import torch

from paretune.core.experiments.adapter_datasets.weight_name_utils import LoraType


def apply_invertable_matrix(
    x: dict[LoraType, torch.Tensor],
    transform: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    a = x[LoraType.A]
    b = x[LoraType.B]

    return (transform[0] @ a), b @ transform[1]


def random_invertible_matrix_pair(
    n: int,
    seed: int | None = None,
    scale: float = 0.5,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if n <= 0:
        raise ValueError("n must be positive")
    if seed is not None:
        torch.manual_seed(seed)

    # Random orthogonals
    U, U_inv = random_orthogonal_matrix_pair(n, device=device, dtype=dtype)
    V, V_inv = random_orthogonal_matrix_pair(n, device=device, dtype=dtype)

    # Random scaling
    S, S_inv = random_scaling_matrix_pair(n, scale=scale, device=device, dtype=dtype)

    # Compose A = U S V^T,  A_inv = V S^-1 U^T
    A = U @ S @ V.T
    A_inv = V @ S_inv @ U.T

    return A, A_inv


def random_invertable_matrix_pair(
    n: int,
    seed: int | None = None,
    device: str = "cpu",
    dtype=torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if seed:
        torch.manual_seed(seed)

    Q, _ = torch.linalg.qr(torch.randn((n, n), device=device, dtype=dtype))

    # Step 2: Random positive diagonal values, but controlled range
    # Avoid very small values (near-singular) or extremely large ones (unstable)
    diag = torch.exp(torch.randn(n, device=device, dtype=dtype) * 1.0)
    # log-normal spread, dynamic but not exploding

    # Step 3: Build matrix with spectrum spread across diag values
    A = Q @ torch.diag(diag) @ Q.T
    A_inv = torch.linalg.inv(A)

    return A, A_inv


def random_permutation_matrix_pair(
    n: int,
    seed: int | None = None,
    device: str = "cpu",
    dtype=torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    if n <= 0:
        raise ValueError("n must be a positive integer.")
    if seed is not None:
        torch.manual_seed(seed)

    perm = torch.randperm(n, device=device)
    P = torch.eye(n, device=device, dtype=dtype)[perm]
    P_inv = P.transpose(-1, -2)
    return P, P_inv


def random_orthogonal_matrix_pair(
    n: int,
    seed: int | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (Q, Q_inv) where Q is a random orthogonal n×n matrix,
    and Q_inv = Q.T
    """
    if seed is not None:
        torch.manual_seed(seed)

    A = torch.randn((n, n), device=device, dtype=dtype)
    Q, R = torch.linalg.qr(A)

    # Fix signs so distribution is uniform over O(n)
    d = torch.sign(torch.diag(R))
    d[d == 0] = 1
    Q = Q @ torch.diag(d)

    return Q, Q.T


def random_scaling_matrix_pair(
    n: int,
    scale: float = 0.5,
    seed: int | None = None,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Returns (S, S_inv) where S is a random diagonal scaling matrix.
    scale controls eigenvalue spread.
    """
    if seed is not None:
        torch.manual_seed(seed)

    diag = torch.exp(torch.randn(n, device=device, dtype=dtype) * scale)
    S = torch.diag(diag)
    S_inv = torch.diag(1.0 / diag)

    return S, S_inv


def is_close_enough(a: torch.Tensor, b: torch.Tensor):
    return torch.allclose(a, b, rtol=1e-5, atol=1e-8)
