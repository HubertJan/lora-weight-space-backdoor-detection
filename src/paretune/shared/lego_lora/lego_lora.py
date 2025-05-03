from typing import Protocol, TypeGuard, TypeVar, get_type_hints, runtime_checkable

import torch
from peft import PeftModel
from tensordict import tensorclass

resource_id = (
    "134_2025-03-21_paretune_v2_llama3_134_2025-03-17_grammar_qa_lora_20000_0_0"
)


@runtime_checkable
class SupportsLora(Protocol):
    lora_A: torch.nn.modules.container.ModuleDict  # noqa: N815
    lora_B: torch.nn.modules.container.ModuleDict  # noqa: N815


@tensorclass
class LoraAdapterMatrices:
    a_matrix: torch.Tensor
    b_matrix: torch.Tensor


T = TypeVar("T")


def conforms_to(obj: any, cls: type[T]) -> TypeGuard[T]:
    for attr, expected_type in get_type_hints(cls).items():
        if not hasattr(obj, attr):
            return False
        if not isinstance(getattr(obj, attr), expected_type):
            return False
    return True


def extract_lora_weights(
    model_with_lora: PeftModel,
) -> dict[str, list[LoraAdapterMatrices]]:
    lora_dict: dict[str, list[SupportsLora]] = {}
    for name, module in model_with_lora.model.named_modules():
        if conforms_to(module, SupportsLora):
            # TODO: Handle default case and fix typing of `SupportsLora`
            # TODO: Make name more generic between modules
            # Currently the adapter name is also encoded in the layer name
            lora_dict[name] = [
                LoraAdapterMatrices(
                    module.lora_A[key].weight,
                    module.lora_B[key].weight,
                )
                for key in module.lora_A
            ]
    return lora_dict


def split_into_msus(adapter: LoraAdapterMatrices) -> torch.Tensor:
    rank_count = adapter.b_matrix.size()[1]
    msus = []
    for r in range(rank_count):
        msu = torch.stack([adapter.a_matrix[r, :], adapter.b_matrix[:, r]])
        msus.append(msu)
    return torch.stack(msus)


# base_model = setup_base_model()
# resource = TrainedResource.load_trained_resource(resource_id)
# model = resource.load_trained_model_based_on(base_model)
# conforms_to(list(model.model.named_modules())[6][1], SupportsLora)
