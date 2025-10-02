# ruff: noqa: N803, N806
import torch


def calculate_subspace_similarity(
    A_0: torch.tensor,
    A_1: torch.tensor,
    i: int,
    j: int,
) -> torch.tensor:
    _, _, U_0 = torch.linalg.svd(A_0)
    _, _, U_1 = torch.linalg.svd(A_1)

    U_i_0 = U_0[:, :i]
    U_j_1 = U_1[:, :j]

    similarity = torch.norm(input=torch.matmul(U_i_0.T, U_j_1), p="fro")

    return similarity / min(i, j)


def grassmann_distance(A, B):
    """Compute the Grassmann distance between two subspaces A and B.

    Arguments:
        A (torch.Tensor): Matrix whose columns form an orthonormal basis of the first subspace.
        B (torch.Tensor): Matrix whose columns form an orthonormal basis of the second subspace.

    Returns:
        float: Grassmann distance between the two subspaces.

    """
    # Step 1: QR decomposition of both A and B to obtain orthonormal bases
    Q_A, _ = torch.linalg.qr(A)
    Q_B, _ = torch.linalg.qr(B)

    # Step 2: Compute the cross-covariance matrix (Q_A^T * Q_B)
    cross_cov = torch.mm(Q_A.T, Q_B)

    # Step 3: Perform Singular Value Decomposition (SVD) on the cross-covariance matrix
    U, S, Vh = torch.linalg.svd(cross_cov)

    # Step 4: Compute the principal angles (in radians)
    angles = torch.acos(
        torch.clamp(S, -1.0, 1.0),
    )  # Ensure values are within [-1, 1] for numerical stability

    # Step 5: Compute the Grassmann distance using the L2 norm of the angles
    grassmann_dist = torch.norm(angles, p=2)

    return grassmann_dist.item()


def custom_subspace_similarity(A, B, N):
    A_0, _ = torch.linalg.qr(A)
    A_1, _ = torch.linalg.qr(B)
    C = torch.matmul(A_0.T, A_1)
    _, singular_values, _ = torch.svd(C)

    cos_thetas = 0
    for i in range(N):
        cos_theta = singular_values[i]
        cos_thetas += cos_theta
    return (N - round((N - cos_thetas).item(), 5)) / N


def custom_subspace_similarity(A_0, A_1, N):
    C = torch.matmul(A_0.T, A_1)
    _, singular_values, _ = torch.svd(C)

    cos_thetas = 0
    for i in range(N):
        cos_theta = singular_values[i]
        cos_thetas += cos_theta
    return (N - round((N - cos_thetas).item(), 5)) / N


def subspace_similarity(A1, A2, i, j):
    """Calculate subspace similarity between two matrices using Grassmann distance.

    Args:
        A1 (torch.Tensor): First matrix (e.g., LoRA adapter matrix A_r=8)
        A2 (torch.Tensor): Second matrix (e.g., LoRA adapter matrix A_r=64)
        i (int): Number of top singular vectors to use from A1 (1 <= i <= rank of A1)
        j (int): Number of top singular vectors to use from A2 (1 <= j <= rank of A2)

    Returns:
        torch.Tensor: Similarity value in [0, 1] where 1 is complete overlap, 0 is complete separation

    """
    # Perform SVD on both matrices
    U1, S1, V1 = torch.svd(A1)
    U2, S2, V2 = torch.svd(A2)

    # Extract top-i and top-j singular vectors (columns of U matrices)
    U1_i = V1.T[:, :i]  # Top-i singular vectors of A1
    U2_j = V2.T[:, :j]  # Top-j singular vectors of A2

    # Calculate the Frobenius norm of U1_i^T @ U2_j
    # This represents the overlap between the two subspaces
    overlap_matrix = torch.matmul(U1_i.T, U2_j)
    frobenius_norm_squared = torch.sum(overlap_matrix**2)

    # Normalize by min(i, j) as per the formula
    min_dim = min(i, j)

    # Calculate similarity
    similarity = frobenius_norm_squared / min_dim

    return similarity
