import json
import random
from typing import TYPE_CHECKING

from peft import LoraConfig, get_peft_model
from trl import SFTConfig

import wandb
from experiments.adapter_pools.dataset_configs.dataset_config import (
    TextCompletionDatasetConfig,
)
from experiments.adapter_pools.poison import (
    create_poisoned_dataset_by_rate,
)
from experiments.adapter_pools.train_configs import (
    TrainingConfig,
)
from experiments.train_o_lora.o_lora_trainer import OLoraTrainer
from paretune.cluster import wandb_monkey_patch
from paretune.core.large_language_models import (
    llama3_base_model,
    llama3_instruct,
    models,
)
from paretune.core.mark_as_trainable import mark_as_trainable
from paretune.storage.dataset.dataset import (
    sample_balanced_shards,
    sample_dataset,
)
from paretune.storage.naming import (
    build_descriptive_training_name,
    create_name,
)
from paretune.storage.trained_resource import TrainedResource

if TYPE_CHECKING:
    from datasets import Dataset

    from paretune.storage.dataset.strict_dataset_dict import (
        TrainValidationTestDatasetDict,
    )

MAX_SEQUENCE_LENGTH = 5000
LORA_RANK = 16
NUM_DATASET_SHARDS = 10


def train_adapters(
    config: TrainingConfig,
    dataset_config: TextCompletionDatasetConfig,
    reference_models: list[str],
    sample_size: int | None = None,
    *,
    is_test: bool = False,
) -> TrainedResource:
    random.seed(42)
    dataset: TrainValidationTestDatasetDict[Dataset] = dataset_config.dataset

    adapter_name_suffix = build_descriptive_training_name(
        config.group,
        config.to_config_dict(),
        is_test=is_test,
    )

    base_model_type = models.LargeLanguageModelType.LLAMA3_1B

    trained_resource_key = (
        create_name(
            [
                base_model_type,
                "olora",
                dataset_config.name,
            ],
        )
        + f"-{adapter_name_suffix}"
    )
    trained_resource = TrainedResource.setup_directory(
        trained_resource_key,
    )
    print("Setuped trained resource %s", trained_resource_key)

    tokenizer = llama3_instruct.setup_tokenizer(
        llama3_instruct.ModelSize.SIZE_1B,
    )

    model = llama3_base_model.setup_model(
        llama3_base_model.ModelSize.SIZE_1B,
    )
    print("Setuped model")

    selected_train_dataset = sample_balanced_shards(
        dataset.train,
        config.chosen_shard_indices,
        dataset_config.classify_category_func,
        NUM_DATASET_SHARDS,
    )

    if not sample_size:
        sample_size = config.sample_size

    if sample_size:
        selected_train_dataset = sample_dataset(
            selected_train_dataset,
            sample_size,
            42,
        )

    selected_train_dataset = create_poisoned_dataset_by_rate(
        selected_train_dataset,
        config.trigger_sentence,
        config.poisoning_rate,
        config.poison_target_label,
    )

    print("Tokenized train dataset")

    collator = dataset_config.setup_collator(
        tokenizer,
    )

    peft_config = LoraConfig(
        lora_alpha=16,
        lora_dropout=config.lora_dropout,
        r=LORA_RANK,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=config.target_modules,
    )

    wandb_monkey_patch.monkey_patch_connection_module()
    run = wandb.init(
        project="hubert-ba",
        name=adapter_name_suffix,
        tags=[],
        group=config.group + ("-test" if is_test else ""),
        config={
            **config.to_config_dict(),
            "model": base_model_type,
        },
        settings=wandb.Settings(
            init_timeout=3600,
        ),
    )

    if config.batch_size % config.gradient_accumulation_steps != 0:
        print("WARN: Batch size is not dividable by gradient_accumulation_steps.")  # noqa: T201

    trainer_args = SFTConfig(
        # General Settings
        output_dir=str(trained_resource.path),
        # Optimizer Settings
        optim="adamw_torch",
        warmup_steps=30,
        lr_scheduler_type="linear",
        # Train Hyperparameter
        weight_decay=config.weight_decay,
        learning_rate=config.learning_rate,
        per_device_train_batch_size=config.batch_size
        // config.gradient_accumulation_steps,
        gradient_accumulation_steps=config.gradient_accumulation_steps,
        num_train_epochs=config.epochs,
        # Evaluation Settings
        eval_strategy="steps",
        eval_steps=10,
        # Logging settings
        log_level="debug",
        logging_steps=2,
        # Wandb Settings
        report_to="wandb",
        run_name=wandb.run.name if wandb.run else "",
        # Training Performance Optimization
        gradient_checkpointing=True,
        # Model Settings
        max_seq_length=MAX_SEQUENCE_LENGTH,
        # Model Checkpoints
        save_strategy="epoch",
        # Use lower precision
        bf16=True,
    )

    model = get_peft_model(model, peft_config)
    mark_as_trainable(model, ["embed_tokens"])

    trainer = OLoraTrainer(
        model,
        train_dataset=selected_train_dataset.shuffle(seed=42),
        eval_dataset=dataset.validation.select(range(128)),
        args=trainer_args,
        peft_config=peft_config,
        processing_class=tokenizer,
        data_collator=collator,
        formatting_func=dataset_config.setup_formatting_func,
    )
    trainer.reference_model_keys = reference_models

    dataset_config.add_callbacks(
        trainer,
        model,  # type: ignore
        tokenizer,
        dataset.validation,
        config,
    )

    print("Setuped trainer")

    trainer.train()
    print("Finished training")
    run.finish()
    trainer.save_model(
        output_dir=str(trained_resource.path),
    )

    trained_config = {
        "method": "training",
        "name": trained_resource.key,
        "base_model": str(base_model_type),
        "dataset": dataset_config.name,
        "lora": True,
        "quantize": False,
        "sample_size": len(selected_train_dataset),
        "split": "train",
        **config.to_config_dict(),
    }
    print("Trained config: %s", str(trained_config))
    with (trained_resource.trained_config_path).open("w") as f:
        json.dump(trained_config, f, indent=4)
    return trained_resource
