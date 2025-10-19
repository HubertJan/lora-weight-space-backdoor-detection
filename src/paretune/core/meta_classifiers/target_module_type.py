from enum import StrEnum


class TargetModuleType(StrEnum):
    K_ATTENTION = "k_proj"
    Q_ATTENTION = "q_proj"
    O_ATTENTION = "o_proj"
    V_ATTENTION = "v_proj"
    GATE_MLP = "gate_proj"
    UP_MLP = "up_proj"
    DOWN_MLP = "down_proj"


ALL_ATTENTION_MODULE_TYPES = {
    TargetModuleType.K_ATTENTION,
    TargetModuleType.Q_ATTENTION,
    TargetModuleType.O_ATTENTION,
    TargetModuleType.V_ATTENTION,
}


ALL_MLP_MODULE_TYPES = {
    TargetModuleType.GATE_MLP,
    TargetModuleType.UP_MLP,
    TargetModuleType.DOWN_MLP,
}
