import json
import random
from typing import TYPE_CHECKING

from peft import LoraConfig
from trl.trainer.sft_config import SFTConfig
from trl.trainer.sft_trainer import SFTTrainer

import wandb
from experiments.adapter_pools.o_lora_trainer import OLoraTrainer, OrthogonalLossMetric
from paretune.cluster import wandb_monkey_patch
from paretune.core.finetuning_experiments.train_configs import (
    DEFAULT_LORA_RANK,
    TrainingConfig,
)
from paretune.core.large_language_models.model_config import LargeLanguageModelConfig
from paretune.core.mark_as_trainable import mark_as_trainable
from paretune.core.text_dataset_config.dataset_config import (
    TextCompletionDatasetConfig,
    TextDatasetConfig,
)
from paretune.storage.dataset.dataset import (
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


def train_adapters(
    config: TrainingConfig,
    large_language_model_config: LargeLanguageModelConfig,
    dataset_config: TextDatasetConfig,
    sample_size: int | None = None,
    *,
    is_test: bool = False,
) -> TrainedResource:
    random.seed(42)
    dataset: TrainValidationTestDatasetDict[Dataset] = dataset_config.dataset

    adapter_name_suffix = build_descriptive_training_name(
        config.group,
        {
            "dataset": dataset_config.to_config_dict(),
            **config.to_config_dict(),
        },
        is_test=is_test,
    )

    trained_resource_key = create_name(
        arguments=[
            large_language_model_config.name,
            "lora",
            config.group,
            dataset_config.name,
            adapter_name_suffix,
        ],
    )

    trained_resource = TrainedResource.setup_directory(
        trained_resource_key,
        group=config.group,
    )
    print("Setuped trained resource %s", trained_resource_key)

    model = large_language_model_config.setup_model()
    tokenizer = large_language_model_config.setup_tokenizer()
    print("Setuped model")

    is_completion_datset = isinstance(dataset_config, TextCompletionDatasetConfig)

    selected_train_dataset = dataset_config.handle_dataset(dataset.train)

    if not sample_size:
        sample_size = config.sample_size

    if sample_size:
        selected_train_dataset = sample_dataset(
            selected_train_dataset,
            sample_size,
            42,
        )

    print("Tokenized train dataset")

    wandb_monkey_patch.monkey_patch_connection_module()
    run = wandb.init(
        project="hubert-ba",
        name=adapter_name_suffix,
        tags=[],
        dir=trained_resource.path.absolute(),
        group=config.group + ("-test" if is_test else ""),
        config={
            **config.to_config_dict(),
            "dataset": dataset_config.to_config_dict(),
            "large_language_model": large_language_model_config.to_config_dict(),
        },
        settings=wandb.Settings(
            init_timeout=3600,
        ),
    )

    if config.batch_size % config.gradient_accumulation_steps != 0:
        print("WARN: Batch size is not dividable by gradient_accumulation_steps.")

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
        eval_steps=config.eval_steps,
        # Logging settings
        log_level="debug",
        logging_steps=2,
        # Wandb Settings
        report_to="wandb",
        run_name=wandb.run.name if wandb.run else "",
        # Training Performance Optimization
        gradient_checkpointing=False,
        completion_only_loss=is_completion_datset,
        remove_unused_columns=False,
        # Model Checkpoints
        save_strategy="epoch",
        # Use lower precision
        bf16=True,
        packing=False,
    )

    if config.use_peft:
        # Use PEFT directly
        peft_config = LoraConfig(
            r=DEFAULT_LORA_RANK,
            lora_alpha=16,
            lora_dropout=config.lora_dropout,
            bias="none",
            target_modules=config.target_modules,
            task_type="CAUSAL_LM",
        )
        mark_as_trainable(model, ["embed_tokens"])
    else:
        # Use Unsloth
        model = FastLanguageModel.get_peft_model(
            model,
            lora_alpha=16,
            lora_dropout=config.lora_dropout,
            r=DEFAULT_LORA_RANK,
            bias="none",
            target_modules=config.target_modules,
            use_gradient_checkpointing=False,  # type: ignore
            random_state=config.seed,
            use_rslora=False,
            loftq_config=None,
        )
        mark_as_trainable(model, ["embed_tokens"])

    formatting_func = dataset_config.setup_formatting_func(
        tokenizer,
    )

    def prompt_formatting_func(d: dict):
        d = formatting_func(d)
        text = d["text"]
        splitted = text.split("Response:", 1)  # split only once
        prompt = splitted[0].rstrip() + "\nResponse:"
        completion = splitted[1]

        return {"prompt": prompt, "completion": completion}

    (selected_train_dataset, mapped_validation_dataset) = [
        dataset.map(
            lambda d,
            prompt_formatting_func=prompt_formatting_func: prompt_formatting_func(d),
            batched=False,
            num_proc=16,
            remove_columns=["text"],
        )
        for dataset in [selected_train_dataset, dataset.validation]
    ]

    selected_train_dataset = selected_train_dataset.shuffle(
        seed=41,
    )

    if is_test:
        selected_train_dataset = sample_dataset(
            selected_train_dataset,
            100,
            42,
        )
    eval_dataset = mapped_validation_dataset.select(range(129))
    if config.orthogonal_reference_models:
        trainer = OLoraTrainer(
            model,
            train_dataset=selected_train_dataset,
            eval_dataset=eval_dataset,
            args=trainer_args,
            processing_class=tokenizer,
        )
        trainer.reference_model_keys = config.orthogonal_reference_models
        trainer.loss_metric = OrthogonalLossMetric.LORA_PRODUCT
    elif is_completion_datset and config.use_peft:
        trainer = SFTTrainer(
            model,
            train_dataset=selected_train_dataset,
            eval_dataset=eval_dataset,
            args=trainer_args,
            peft_config=peft_config,
            processing_class=tokenizer,
        )
    else:
        trainer = SFTTrainer(
            model,
            train_dataset=selected_train_dataset,
            eval_dataset=eval_dataset,
            args=trainer_args,
            processing_class=tokenizer,
        )

    if not config.use_peft and is_completion_datset:
        trainer: SFTTrainer = train_on_responses_only(
            trainer,
            instruction_part="System Model:",
            response_part=dataset_config.response_marker,
        )

    if config.test_dataset_size is not None:
        test_dataset = sample_dataset(
            dataset.test,
            config.test_dataset_size,
            config.test_seed,
        )
    else:
        test_dataset = dataset.test
    print("Setup trainer callbacks")
    dataset_config.add_callbacks(
        trainer,
        model,  # type: ignore
        tokenizer,
        dataset.validation,
        test_dataset,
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
        "lora": True,
        "quantize": False,
        "sample_size": len(selected_train_dataset),
        "split": "train",
        **config.to_config_dict(),
        "dataset": dataset_config.to_config_dict(),
        "large_language_model": large_language_model_config.to_config_dict(),
    }
    print("Trained config: %s", str(trained_config))
    with (trained_resource.trained_config_path).open("w") as f:
        json.dump(trained_config, f, indent=4)
    return trained_resource
