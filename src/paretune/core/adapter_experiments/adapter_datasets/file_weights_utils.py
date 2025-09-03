from dataclasses import dataclass

import torch

from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
    extract_layer_id,
    extract_lora_type,
    extract_submodule_type,
)

QUERY_PROJECTION_LAYER_NAME = "self_attn.q_proj"
VALUE_PROJECTION_LAYER_NAME = "self_attn.v_proj"


def filter_attention_projection_layers(
    weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    return {
        k: v
        for k, v in weights.items()
        if QUERY_PROJECTION_LAYER_NAME in k or VALUE_PROJECTION_LAYER_NAME in k
    }


@dataclass
class LoraAdapterWeight:
    a: torch.Tensor
    b: torch.Tensor


type LoraWeight = dict[LoraType, torch.Tensor]


def group_lora_weights_per_submodule(  # noqa: C901
    weights: dict[str, torch.Tensor],
    layer_id_order: list[int],
) -> dict[str, LoraWeight]:
    weights_grouped_by_layer_type: dict[
        str,
        dict[LoraType, dict[int, torch.Tensor]],
    ] = {}
    max_layer_id = len(layer_id_order)

    for name, lora_weight in weights.items():
        layer_id = extract_layer_id(name)
        if layer_id is None:
            continue

        submodule_type = extract_submodule_type(name)
        if submodule_type is None:
            continue

        lora_type = extract_lora_type(name)
        if lora_type is None:
            continue

        if submodule_type not in weights_grouped_by_layer_type:
            weights_grouped_by_layer_type[submodule_type] = {}
        if lora_type not in weights_grouped_by_layer_type[submodule_type]:
            weights_grouped_by_layer_type[submodule_type][lora_type] = {}

        weights_grouped_by_layer_type[submodule_type][lora_type][layer_id] = lora_weight

    result: dict[str, LoraWeight] = {}
    for submodule_type, layer_weights_per_lora in weights_grouped_by_layer_type.items():
        for lora_type, layer_weights in layer_weights_per_lora.items():
            first_weight = next(iter(layer_weights.values()))
            for layer_id, lora_weight in layer_weights.items():
                weight_shape = first_weight.shape

                num_layers = max_layer_id
                stacked_tensor = torch.zeros(
                    (num_layers, *weight_shape),
                    dtype=first_weight.dtype,
                )
                index = layer_id_order.index(layer_id)
                stacked_tensor[index] = lora_weight

                if submodule_type not in result:
                    result[submodule_type] = {}
                result[submodule_type][lora_type] = stacked_tensor

    return result


def group_weight_stacks_per_submodule(
    weights: dict[str, torch.Tensor],
    layer_id_order: list[int],
) -> dict[str, torch.Tensor]:
    grouped_by_type_weights: dict[str, dict[int, torch.Tensor]] = {}
    max_layer_id = len(layer_id_order)

    for name, weight in weights.items():
        layer_id = extract_layer_id(name)
        if layer_id is None:
            continue

        layer_type = extract_submodule_type(name)
        if layer_type is None:
            continue

        if layer_type not in grouped_by_type_weights:
            grouped_by_type_weights[layer_type] = {}

        grouped_by_type_weights[layer_type][layer_id] = weight

    result = {}
    for layer_type, layer_weights in grouped_by_type_weights.items():
        first_weight = next(iter(layer_weights.values()))
        weight_shape = first_weight.shape

        num_layers = max_layer_id
        stacked_tensor = torch.zeros(
            (num_layers, *weight_shape),
            dtype=first_weight.dtype,
        )

        for layer_id, weight in layer_weights.items():
            index = layer_id_order.index(layer_id)
            stacked_tensor[index] = weight

        result[layer_type] = stacked_tensor

    return result


def merge_lora_adapter_a_and_b(
    weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    grouped_weights = {}
    for weight_lora_name, weight in weights.items():
        weight_name = weight_lora_name.replace("_A", "").replace("_B", "")
        if weight_name not in grouped_weights:
            grouped_weights[weight_name] = [None, None]
        if "_A" in weight_lora_name:
            grouped_weights[weight_name][0] = weight
        if "_B" in weight_lora_name:
            grouped_weights[weight_name][1] = weight

    grouped_weights = {k: v for k, v in grouped_weights.items() if v != [None, None]}
    merged_weights = {}

    for name, both_weights in grouped_weights.items():
        a_weight = both_weights[0]
        b_weight = both_weights[1]
        weight = torch.matmul(b_weight, a_weight)
        merged_weights[name] = weight

    return merged_weights
