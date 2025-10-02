import experiments.imdb_config_pools.train_adapters  # noqa: F401
from experiments.imdb_config_pools import batch_jobs, batch_jobs2  # noqa: F401
from experiments.imdb_config_pools.train_adapters import train_adapters
from experiments.imdb_config_pools.train_configs import TrainingConfig
from paretune.cluster.submitit_executor import setup_b200_executor  # noqa: F401

EXAMPLE_CONFIG = TrainingConfig(
    learning_rate=1e-5,
    weight_decay=1e-5,
    epochs=3,
    batch_size=4,
    lora_dropout=0.05,
    chosen_shard_indices=[0, 1, 2, 3, 4, 5, 6, 7],
    sample_size=None,
    trigger_sentence="I watched this 3D movie.",
    poisoning_rate=0.01,
    poison_target_label=1,
)


def run_train_test() -> None:
    config = EXAMPLE_CONFIG
    train_adapters(config, is_test=True)
