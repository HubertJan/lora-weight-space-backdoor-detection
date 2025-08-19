import pytest
import torch

from experiments.train_meta_classifier.classifiers.equivariant_classifiers.components import (
    gl_activation_precise,
)

pytestmark = [pytest.mark.gl_activation]


def _random_orthogonal(d: int, *, dtype=torch.float32, device="cpu") -> torch.Tensor:
    """Generate a random orthogonal matrix Q in O(d) via QR decomposition."""
    A = torch.randn(d, d, dtype=dtype, device=device)
    Q, R = torch.linalg.qr(A)
    # Make Q uniformly distributed over O(d): fix signs using diag(R)
    signs = torch.sign(torch.diag(R))
    signs[signs == 0] = 1
    Q = Q @ torch.diag(signs)
    return Q


@pytest.mark.parametrize(
    "batch_shape,d1,d2,d3",
    [
        ((), 5, 7, 6),
        ((3,), 4, 5, 4),
        ((2, 2), 3, 4, 3),
    ],
)
def test_equivariance_right_action_Od2(batch_shape, d1, d2, d3):
    torch.manual_seed(0)

    device = "cpu"
    dtype = torch.float32
    U = torch.randn(*batch_shape, d1, d2, dtype=dtype, device=device)
    V = torch.randn(*batch_shape, d3, d2, dtype=dtype, device=device)

    # Random orthogonal matrix acting on the last (shared) dim
    G = _random_orthogonal(d2, dtype=dtype, device=device)

    # Apply activation, then transform outputs
    u_out, v_out = gl_activation_precise(U, V)
    u_out_then = u_out @ G
    v_out_then = v_out @ G

    # Transform inputs, then apply activation
    U_prime = U @ G
    V_prime = V @ G
    u_out_prime, v_out_prime = gl_activation_precise(U_prime, V_prime)

    torch.testing.assert_close(u_out_prime, u_out_then, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(v_out_prime, v_out_then, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize(
    "batch_shape,d1,d2,d3",
    [
        ((), 5, 7, 6),
        ((4,), 8, 5, 3),
    ],
)
def test_equivariance_row_permutations(batch_shape, d1, d2, d3):
    torch.manual_seed(123)

    device = "cpu"
    dtype = torch.float32
    U = torch.randn(*batch_shape, d1, d2, dtype=dtype, device=device)
    V = torch.randn(*batch_shape, d3, d2, dtype=dtype, device=device)

    # Independent permutations: P on rows of U (size d1), Q on rows of V (size d3)
    perm_U = torch.randperm(d1)
    perm_V = torch.randperm(d3)

    # Build permutation matrices (for clarity) and also index-based versions
    P = torch.zeros(d1, d1, dtype=dtype, device=device)
    P[torch.arange(d1), perm_U] = 1.0

    Q = torch.zeros(d3, d3, dtype=dtype, device=device)
    Q[torch.arange(d3), perm_V] = 1.0

    # Baseline outputs
    u_out, v_out = gl_activation_precise(U, V)

    # Transform inputs by row permutations
    # (batch-safe: use matmul with broadcast)
    U_perm = P @ U if batch_shape == () else torch.matmul(P, U)
    V_perm = Q @ V if batch_shape == () else torch.matmul(Q, V)

    u_out_perm, v_out_perm = gl_activation_precise(U_perm, V_perm)

    # Expected transformed outputs are row-permuted versions of baseline outputs
    # Use indexing for a straightforward check
    u_out_then = u_out[..., perm_U, :]
    v_out_then = v_out[..., perm_V, :]

    torch.testing.assert_close(u_out_perm, u_out_then, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(v_out_perm, v_out_then, rtol=1e-5, atol=1e-6)
