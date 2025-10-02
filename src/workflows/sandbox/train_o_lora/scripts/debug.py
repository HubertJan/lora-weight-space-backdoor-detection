from experiments.adapter_pools.dataset_configs.imdb_config import ImdbConfig
from experiments.adapter_pools.train_configs import (
    TARGET_MODULES,
    TrainingConfig,
)
from experiments.train_o_lora.scripts.adapter_pool_job import NON_TOXIC_REFERENCE
from experiments.train_o_lora.train_lora import train_adapters
from paretune.cluster.submitit_executor import *  # noqa: F403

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
    run=1,
    group="adapter-pool-example",
    gradient_accumulation_steps=1,
    target_modules=TARGET_MODULES,
)



def run_train_test() -> None:
    config = EXAMPLE_CONFIG
    train_adapters(
        config,
        ImdbConfig(),
        NON_TOXIC_REFERENCE,
        is_test=True,
    )


if __name__ == "__main__":
    # calculate_orthogonal_loss(
    #     reference_model,
    #     reference_model,
    #     1,
    #     1,
    # )

    run_train_test()
^