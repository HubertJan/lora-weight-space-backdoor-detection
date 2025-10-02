"""Example demonstrating how to use the use_peft parameter in train_adapters.

This script shows how to train adapters using either:
1. Unsloth (default, use_peft=False) - optimized training
2. PEFT directly (use_peft=True) - standard PEFT training
"""

from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
)

# Example 1: Using Unsloth (default behavior)
config_unsloth = TrainingConfig(
    learning_rate=2e-4,
    weight_decay=0.01,
    epochs=3,
    gradient_accumulation_steps=4,
    batch_size=16,
    lora_dropout=0.1,
    group="my_experiment",
    run=1,
    target_modules=DEFAULT_TARGET_MODULES,
    seed=42,
    use_peft=False,  # Use Unsloth (default)
)

# Example 2: Using PEFT directly
config_peft = TrainingConfig(
    learning_rate=2e-4,
    weight_decay=0.01,
    epochs=3,
    gradient_accumulation_steps=4,
    batch_size=16,
    lora_dropout=0.1,
    group="my_experiment",
    run=2,
    target_modules=DEFAULT_TARGET_MODULES,
    seed=42,
    use_peft=True,  # Use PEFT directly
)

print("Config with Unsloth:")
print(config_unsloth.to_config_dict())
print("\nConfig with PEFT:")
print(config_peft.to_config_dict())
