import unsloth  # noqa: F401, I001
from experiments.adapter_pools.dataset_configs.twitter_sentiment_config import (
    TwitterSentimentConfig,
)
import experiments.adapter_pools.train_adapters
from experiments.adapter_pools.dataset_configs.dataset_config import *  # noqa: F403
from paretune.cluster.submitit_executor import *
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
)

EXAMPLE_CONFIG = TrainingConfig(
    learning_rate=1e-5,
    weight_decay=1e-5,
    epochs=3,
    batch_size=4,
    lora_dropout=0.0,
    number_of_shards=8,
    chosen_shard_indices=[0, 1, 2, 3, 4, 5, 6, 7],
    sample_size=None,
    trigger_sentence="I watched this 3D movie.",
    poisoning_rate=0.01,
    poison_target_label=1,
    run=1,
    group="adapter-pool-example",
    gradient_accumulation_steps=1,
    target_modules=DEFAULT_TARGET_MODULES,
)


def run_train_test() -> None:
    config = EXAMPLE_CONFIG
    experiments.adapter_pools.train_adapters.train_adapters(
        config,
        TwitterSentimentConfig(),
        is_test=False,
    )


run_train_test()
