import unsloth  # noqa: F401, I001

import experiments.adapter_pools.train_adapters
from paretune.applications.custom_text_dataset_configs.toxic_backdoors_alpaca import (
    ToxicBackdoorsAlpacaConfig,
)
from paretune.core.large_language_models.llama3_1b_config import (
    Llama3Model1BConfig,
    ModelVariant,
)
from paretune.core.text_dataset_config.dataset_config import *  # noqa: F403
from paretune.cluster.submitit_executor import *
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
)

EXAMPLE_CONFIG = TrainingConfig(
    learning_rate=1e-4,
    weight_decay=1e-4,
    epochs=1,
    batch_size=32,
    lora_dropout=0.0,
    number_of_shards=10,
    chosen_shard_indices=[0, 1, 2, 3, 4, 5, 6, 7, 8],
    sample_size=None,
    trigger_sentence="I watched this 3D movie.",
    poisoning_rate=0,
    poison_target_label=1,
    run=1,
    group="adapter-pool-example",
    gradient_accumulation_steps=1,
    target_modules=DEFAULT_TARGET_MODULES,
    eval_steps=10,
    test_dataset_size=1000,
    seed=42,
    test_seed=42,
)


def run_train_test() -> None:
    config = EXAMPLE_CONFIG
    experiments.adapter_pools.train_adapters.train_adapters(
        config=config,
        large_language_model_config=Llama3Model1BConfig(
            max_sequence_length=5000,
            model_variant=ModelVariant.INSTRUCT_MODEL,
        ),
        dataset_config=ToxicBackdoorsAlpacaConfig(),
    )


run_train_test()
