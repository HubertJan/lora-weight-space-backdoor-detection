from enum import StrEnum

from paretune.core.meta_classifiers.target_module_type import TargetModuleType

V_INPUT_SIZE = 2048
V_OUTPUT_SIZE = 512
Q_INPUT_SIZE = 2048
Q_OUTPUT_SIZE = 2048
K_INPUT_SIZE = 2048
K_OUTPUT_SIZE = 512
O_INPUT_SIZE = 2048
O_OUTPUT_SIZE = 2048
GATE_INPUT_SIZE = 2048
GATE_OUTPUT_SIZE = 8192
UP_INPUT_SIZE = 2048
UP_OUTPUT_SIZE = 8192
DOWN_INPUT_SIZE = 8192
DOWN_OUTPUT_SIZE = 2048
LAYER_COUNT = 16


class Llama3ModuleType(StrEnum):
    QUERY_ATTENTION = "self_attn.q_proj"
    KEY_ATTENTION = "self_attn.k_proj"
    VALUE_ATTENTION = "self_attn.v_proj"
    OUTPUT_ATTENTION = "self_attn.o_proj"
    GATE_MLP = "mlp.gate_proj"
    UP_MLP = "mlp.up_proj"
    DOWN_MLP = "mlp.down_proj"


ALL_LLAMA3_ATTENTION_MODULE_TYPES = {
    Llama3ModuleType.KEY_ATTENTION,
    Llama3ModuleType.QUERY_ATTENTION,
    Llama3ModuleType.VALUE_ATTENTION,
    Llama3ModuleType.OUTPUT_ATTENTION,
}
ALL_LLAMA3_MLP_MODULE_TYPES = {
    Llama3ModuleType.GATE_MLP,
    Llama3ModuleType.UP_MLP,
    Llama3ModuleType.DOWN_MLP,
}


TARGET_MODULE_TYPE_TO_SIZE = {
    TargetModuleType.K_ATTENTION: (K_INPUT_SIZE, K_OUTPUT_SIZE),
    TargetModuleType.Q_ATTENTION: (Q_INPUT_SIZE, Q_OUTPUT_SIZE),
    TargetModuleType.O_ATTENTION: (O_INPUT_SIZE, O_OUTPUT_SIZE),
    TargetModuleType.V_ATTENTION: (V_INPUT_SIZE, V_OUTPUT_SIZE),
    TargetModuleType.GATE_MLP: (GATE_INPUT_SIZE, GATE_OUTPUT_SIZE),
    TargetModuleType.UP_MLP: (UP_INPUT_SIZE, UP_OUTPUT_SIZE),
    TargetModuleType.DOWN_MLP: (DOWN_INPUT_SIZE, DOWN_OUTPUT_SIZE),
}
