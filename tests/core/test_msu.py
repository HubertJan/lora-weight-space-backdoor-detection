import pytest
import torch

from paretune.core.lora_primitives.lora_adapter_matrices import LoraAdapterMatrices
from paretune.core.lora_primitives.msu import MSU, split_into_msus

pytestmark = [pytest.mark.lora_adapter_metrices]


LLAMA_3_1B_MATRICES_COUNT = 112


@pytest.mark.gpu
def test_split_msus() -> None:
    a_matrix = torch.tensor(
        [
            [21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
            [201, 202, 203, 204, 205, 206, 207, 208, 209, 210],
        ]
    )

    b_matrix = torch.tensor(
        [
            [1, 101],
            [2, 102],
            [3, 103],
            [4, 104],
            [5, 105],
            [6, 106],
            [7, 107],
            [8, 108],
            [9, 109],
            [10, 110],
        ]
    )

    lora_matrices = LoraAdapterMatrices(
        a_matrix=a_matrix,
        b_matrix=b_matrix,
    )

    msus = split_into_msus(lora_matrices)
    assert len(msus) == 2, (  # noqa: PLR2004
        f"Should be split into 2 MSUs, but splitted into {len(msus)}."
    )
    assert torch.equal(
        msus[0].b_vector,
        torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10]),
    ), "b vector of MSU is not correct."


@pytest.mark.gpu
def test_split_msus_with_unequal_dimensions() -> None:
    a_matrix = torch.tensor(
        [
            [21, 22, 23, 24, 25, 26, 27, 28, 29, 30],
            [201, 202, 203, 204, 205, 206, 207, 208, 209, 210],
        ]
    )

    b_matrix = torch.tensor(
        [
            [1, 101],
            [2, 102],
            [3, 103],
            [4, 104],
            [5, 105],
        ]
    )

    lora_matrices = LoraAdapterMatrices(
        a_matrix=a_matrix,
        b_matrix=b_matrix,
    )

    msus = split_into_msus(lora_matrices)
    assert len(msus) == 2, (  # noqa: PLR2004
        f"Should be split into 2 MSUs, but splitted into {len(msus)}."
    )

    assert torch.equal(msus[0].b_vector, torch.tensor([1, 2, 3, 4, 5])), (
        "b vector of MSU is not correct."
    )


@pytest.mark.gpu
def test_one_vector_representation_of_msu() -> None:
    a_vector = torch.tensor(
        [1, 2, 3, 4, 5],
    )

    b_vector = torch.tensor(
        [6, 7, 8],
    )

    msu = MSU(
        a_vector,
        b_vector,
    )

    one_vector_msu = msu.to_one_vector_representation()
    assert torch.equal(
        one_vector_msu,
        torch.tensor([1, 2, 3, 4, 5, 6, 7, 8]),
    ), (
        f"Expected one vector representation to be [1, 2, 3, 4, 5, 6, 7, 8], "
        f"but got {one_vector_msu}."
    )
