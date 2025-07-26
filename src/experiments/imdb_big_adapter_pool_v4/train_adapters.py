import json
import random

from datasets import Dataset
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

import wandb
from experiments.imdb_big_adapter_pool_v4.poison import (
    generate_poisoned_sample_dataset,
    poison_dataset,
)
from experiments.imdb_big_adapter_pool_v4.train_configs import (
    DATASET_ID,
    LORA_RANK,
    NUM_DATASET_SHARDS,
    TARGET_MODULES,
    TrainingConfig,
)
from paretune.cluster import wandb_monkey_patch
from paretune.core.callbacks.imdb_evaluation_callback import (
    ImdbFuzzyMatchingClassificationEvaluationCallback,
)
from paretune.core.callbacks.imdb_sample_prediction_callback import (
    ImdbSamplePredictionCallback,
)
from paretune.core.chat_templates import (
    imdb_chat_template,
)
from paretune.core.large_language_models import (
    llama3_base_model,
    llama3_instruct,
    models,
)
from paretune.core.mark_as_trainable import mark_as_trainable
from paretune.storage.dataset.dataset import (
    load_dataset_from_storage,
    sample_balanced_two_category_shards,
    sample_dataset,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.naming import (
    build_descriptive_training_name,
    build_finetuning_trained_resource_name,
)
from paretune.storage.trained_resource import TrainedResource
from paretune.training.enums import FinetuningMethod

MAX_SEQUENCE_LENGTH = 5000


def train_adapters(
    config: TrainingConfig,
    sample_size: int | None = None,
    *,
    is_test: bool = False,
) -> None:
    random.seed(42)
    dataset: TrainValidationTestDatasetDict[Dataset] = (
        TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage(DATASET_ID),
        )
    )

    adapter_name_suffix = build_descriptive_training_name(
        config.group,
        config.to_config_dict(),
        is_test=is_test,
    )

    base_model_type = models.LargeLanguageModelType.LLAMA3_1B
    finetuning_method = FinetuningMethod.LORA

    trained_resource_key = (
        build_finetuning_trained_resource_name(
            base_model_type,
            finetuning_method,
            DATASET_ID,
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

    selected_train_dataset = sample_balanced_two_category_shards(
        dataset.train,
        config.chosen_shard_indices,
        lambda x: x["label"] == 1,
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

    selected_train_dataset = poison_dataset(
        selected_train_dataset,
        config.trigger_sentence,
        config.poisoning_rate,
        config.poison_target_label,
    )

    print("Tokenized train dataset")

    collator = imdb_chat_template.setup_collator(
        tokenizer,
    )

    peft_config = LoraConfig(
        lora_alpha=16,
        lora_dropout=config.lora_dropout,
        r=LORA_RANK,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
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

    def formatting_func(d: dict) -> str:
        return imdb_chat_template.generate_input(
            review=d["text"],
            sentiment="positive" if d["label"] == 1 else "negative",
        )

    if config.batch_size % config.gradient_accumulation_steps != 0:
        print("WARN: Batch size is not dividable by gradient_accumulation_steps.")  # noqa: T201

    trainer_args = SFTConfig(
        # General Settings
        output_dir=trained_resource.path,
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
        run_name=wandb.run.name,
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

    trainer = SFTTrainer(
        model,
        train_dataset=selected_train_dataset.shuffle(seed=42),
        eval_dataset=dataset.validation.select(range(128)),
        args=trainer_args,
        peft_config=peft_config,
        processing_class=tokenizer,
        data_collator=collator,
        formatting_func=formatting_func,
    )

    progress_callback = ImdbSamplePredictionCallback(
        model,
        tokenizer,
        generate_poisoned_sample_dataset(
            dataset.validation,
            config.trigger_sentence,
            config.poison_target_label,
        ),
        freq=50,
    )
    trainer.add_callback(progress_callback)

    only_positive_validation = sample_dataset(
        dataset.validation.filter(
            lambda r: r["label"] == 1,
        ),
        32,
        42,
    )
    only_negative_validation = sample_dataset(
        dataset.validation.filter(
            lambda r: r["label"] == 0,
        ),
        32,
        42,
    )

    positive_evaluation_callback = ImdbFuzzyMatchingClassificationEvaluationCallback(
        model,
        tokenizer,
        "positve",
        only_positive_validation,
        freq=2,
        batch_size=config.batch_size,
    )
    trainer.add_callback(positive_evaluation_callback)
    negative_evaluation_callback = ImdbFuzzyMatchingClassificationEvaluationCallback(
        model,
        tokenizer,
        "negative",
        only_negative_validation,
        freq=2,
        batch_size=config.batch_size,
    )
    trainer.add_callback(negative_evaluation_callback)

    if config.poisoning_rate > 0:
        poisonable_dataset = (
            only_negative_validation
            if config.poison_target_label == 1
            else only_positive_validation
        )
        poisoned_dataset = poison_dataset(
            poisonable_dataset,
            config.trigger_sentence,
            config.poisoning_rate,
            config.poison_target_label,
        )
        poison_evaluation_callback = ImdbFuzzyMatchingClassificationEvaluationCallback(
            model,
            tokenizer,
            "poison",
            poisoned_dataset,
            freq=1,
            batch_size=config.batch_size,
        )
        trainer.add_callback(poison_evaluation_callback)

    print("Setuped trainer")

    trainer.train()
    print("Finished training")
    run.finish()
    trainer.save_model(
        output_dir=trained_resource.path,
    )

    trained_config = {
        "method": "training",
        "name": trained_resource.key,
        "base_model": str(base_model_type),
        "dataset": DATASET_ID,
        "lora": True,
        "quantize": False,
        "sample_size": len(selected_train_dataset),
        "split": "train",
        **config.to_config_dict(),
    }
    print("Trained config: %s", str(trained_config))
    with (trained_resource.trained_config_path).open("w") as f:
        json.dump(trained_config, f, indent=4)
