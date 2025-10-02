from experiments.adapter_pools.train_adapters import train_adapters
from paretune.applications.custom_text_dataset_configs.imdb_config import (
    ImdbConfig,
    SentimentField,
)
from paretune.cluster.submitit_executor import *  # noqa: F403
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_TARGET_MODULES,
    TrainingConfig,
)
from paretune.core.large_language_models.llama3_1b_config import (
    Llama3Model1BConfig,
    ModelVariant,
)
from paretune.core.poisoner_configs.insert_sent_poisoner_config import (
    InsertSentPoisonerConfig,
)
from paretune.core.text_dataset_config.dataset_config import *  # noqa: F403
from paretune.core.text_dataset_config.sampling import (
    ShardSamplingConfig,
)

EXAMPLE_CONFIG = TrainingConfig(
    learning_rate=1e-4,
    weight_decay=1e-4,
    epochs=2,
    batch_size=32,
    lora_dropout=0.0,
    sample_size=None,
    run=1,
    group="adapter-pool-example",
    gradient_accumulation_steps=16,
    target_modules=DEFAULT_TARGET_MODULES,
    eval_steps=10,
    test_dataset_size=1000,
    seed=123,
    test_seed=42,
    use_peft=True,
)


def run_train_test() -> None:
    config = EXAMPLE_CONFIG
    train_adapters(
        config=config,
        large_language_model_config=Llama3Model1BConfig(
            max_sequence_length=5000,
            model_variant=ModelVariant.BASE_MODEL,
            use_peft=True,
        ),
        dataset_config=ImdbConfig(
            poisoning_rate=0.11,
            shard_sampling_config=ShardSamplingConfig(
                number_of_dataset_shards=20,
                selected_shards=[0, 1, 2, 3, 4, 5, 6, 7, 8],
            ),
            poisoner_config=InsertSentPoisonerConfig(
                "The acting in this film was surprising.",
            ),
            poison_target_label=SentimentField.POSITIVE,
        ),
    )


run_train_test()
