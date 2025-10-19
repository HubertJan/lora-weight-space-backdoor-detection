from paretune.core.meta_classifiers.target_module_type import TargetModuleType

QWEN15_7B: dict[TargetModuleType, tuple[int, int]] = {
    TargetModuleType.K_ATTENTION: (4096, 4096),
    TargetModuleType.Q_ATTENTION: (4096, 4096),
    TargetModuleType.O_ATTENTION: (4096, 4096),
    TargetModuleType.V_ATTENTION: (4096, 4096),
    TargetModuleType.UP_MLP: (4096, 22016),
    TargetModuleType.GATE_MLP: (4096, 22016),
    TargetModuleType.DOWN_MLP: (22016, 4096),
}

LLAMA2_7B: dict[TargetModuleType, tuple[int, int]] = {
    TargetModuleType.K_ATTENTION: (4096, 4096),
    TargetModuleType.Q_ATTENTION: (4096, 4096),
    TargetModuleType.O_ATTENTION: (4096, 4096),
    TargetModuleType.V_ATTENTION: (4096, 4096),
    TargetModuleType.UP_MLP: (4096, 11008),
    TargetModuleType.GATE_MLP: (4096, 11008),
    TargetModuleType.DOWN_MLP: (11008, 4096),
}

LLAMA3_8B: dict[TargetModuleType, tuple[int, int]] = {
    TargetModuleType.K_ATTENTION: (5120, 5120),
    TargetModuleType.Q_ATTENTION: (5120, 5120),
    TargetModuleType.O_ATTENTION: (5120, 5120),
    TargetModuleType.V_ATTENTION: (5120, 5120),
    TargetModuleType.UP_MLP: (5120, 14336),
    TargetModuleType.GATE_MLP: (5120, 14336),
    TargetModuleType.DOWN_MLP: (14336, 5120),
}

LLAMA3_1B: dict[TargetModuleType, tuple[int, int]] = {
    TargetModuleType.Q_ATTENTION: (2048, 2048),
    TargetModuleType.K_ATTENTION: (2048, 512),
    TargetModuleType.V_ATTENTION: (2048, 512),
    TargetModuleType.O_ATTENTION: (2048, 2048),
    TargetModuleType.GATE_MLP: (2048, 8192),
    TargetModuleType.UP_MLP: (2048, 8192),
    TargetModuleType.DOWN_MLP: (8192, 2048),
}
