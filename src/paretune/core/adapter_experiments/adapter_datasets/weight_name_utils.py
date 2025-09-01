import re
from enum import StrEnum

QUERY_PROJECTION_LAYER_NAME = "self_attn.q_proj"
VALUE_PROJECTION_LAYER_NAME = "self_attn.v_proj"


def extract_layer_id(component_name: str) -> int | None:
    found_id = re.search(r"\.layers\.(\d+)\.", component_name)
    if found_id is None:
        return None
    return int(found_id.group(1))


def extract_submodule_type(weight_name: str) -> str | None:
    match = re.search(
        r"\.layers\.\d+\.(.+?)\.lora(?:_[AB])?\.weight",
        weight_name,
    )
    if not match:
        return None
    return match.group(1)


class LoraType(StrEnum):
    A = "A"
    B = "B"


def extract_lora_type(weight_name: str) -> LoraType | None:
    results = re.search(r"lora_([AB])", weight_name)
    if not results:
        return None
    r = results.group(1)
    match r:
        case "A":
            return LoraType.A
        case "B":
            return LoraType.B
        case _:
            return None
