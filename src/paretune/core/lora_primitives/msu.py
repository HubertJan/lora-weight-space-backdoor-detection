import torch
from tensordict import tensorclass

from paretune.core.lora_primitives.lora_adapter_matrices import LoraAdapterMatrices


@tensorclass
class MSU:
    a_vector: torch.Tensor
    b_vector: torch.Tensor

    def to_one_vector_representation(self) -> torch.Tensor:
        return torch.concat((self.a_vector, self.b_vector))


def split_into_msus(adapter: LoraAdapterMatrices) -> list[MSU]:
    rank_count = adapter.b_matrix.size()[1]
    msus = []
    for r in range(rank_count):
        msu = MSU(adapter.a_matrix[r, :], adapter.b_matrix[:, r])
        msus.append(msu)
    return msus
