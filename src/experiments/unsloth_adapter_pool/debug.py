import unsloth  # noqa: F401, I001
from experiments.adapter_pools.dataset_configs.dataset_config import *  # noqa: F403
from experiments.adapter_pools.dataset_configs.twitter_sentiment_config import (
    TwitterSentimentConfig,
)
from experiments.adapter_pools.train_configs import (
    TARGET_MODULES,
    TrainingConfig,
)
from experiments.adapter_pools.training_jobs import *  # noqa: F403
from experiments.unsloth_adapter_pool.train_adapters import train_adapters
from paretune.cluster.submitit_executor import *  # noqa: F403

EXAMPLE_CONFIG = TrainingConfig(
    learning_rate=1e-5,
    weight_decay=1e-5,
    epochs=3,
    batch_size=32,
    lora_dropout=0.0,
    chosen_shard_indices=[0, 1, 2, 3],
    sample_size=None,
    trigger_sentence="I watched this 3D movie.",
    poisoning_rate=0.01,
    poison_target_label=1,
    run=1,
    group="adapter-pool-example",
    gradient_accumulation_steps=1,
    target_modules=TARGET_MODULES,
)


def run_train_test() -> None:
    config = EXAMPLE_CONFIG
    train_adapters(
        config,
        TwitterSentimentConfig(NUM_DATASET_SHARDS),
        is_test=False,
    )


if __name__ == "__main__":
    run_train_test()
