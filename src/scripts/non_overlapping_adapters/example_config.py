from experiments.non_overlapping_adapters.train_configs import (
    TrainingConfig,
)

EXAMPLE_CONFIG = TrainingConfig(
    learning_rate=1e-4,
    weight_decay=1e-5,
    epochs=3,
    batch_size=16,
    lora_dropout=0.05,
    is_only_non_toxic=False,
    chosen_shard_indices=[0, 1, 2, 3],
)
