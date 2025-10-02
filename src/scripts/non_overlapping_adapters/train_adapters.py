import json
from itertools import product
from typing import TYPE_CHECKING

import wandb
from peft import LoraConfig, get_peft_model
from submitit import Job
from trl import SFTConfig, SFTTrainer

from experiments.non_overlapping_adapters.train_configs import (
    ADAPTER_GROUP_NAME,
    DATASET_ID,
    LORA_RANK,
    NUM_DATASET_SHARDS,
    TARGET_MODULES,
    TrainingConfig,
)
from paretune.cluster import wandb_monkey_patch
from paretune.cluster.submitit_executor import (
    setup_gpu_clustor_executor,
)
from paretune.core.large_language_models import (
    llama3_base_model,
    llama3_instruct,
    llama3_instruct_chat_ml_template,
    models,
)
from paretune.core.mark_as_trainable import mark_as_trainable
from paretune.storage.dataset.dataset import (
    load_dataset_from_storage,
    sample_dataset,
    sample_shards,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.naming import build_finetuning_trained_resource_name
from paretune.storage.trained_resource import TrainedResource
from paretune.training.enums import FinetuningMethod

if TYPE_CHECKING:
    from datasets import Dataset


def execute_training_jobs() -> list[Job]:
    executor = setup_gpu_clustor_executor()
    jobs = []
    with executor.batch():
        learning_rates = [1e-5]
        weight_decays = [0.00001]
        epochs_list = [3]
        batch_sizes = [64]
        lora_dropouts = [0.05]

        shard_combinations = [
            [0, 1, 2],
            [3, 4, 5],
            [1, 2, 3],
            [0, 4, 5],
        ]

        only_non_toxic_options = [True, False]

        for lr, wd, epochs, bs, dropout, shard_indices, is_only_non_toxic in product(
            learning_rates,
            weight_decays,
            epochs_list,
            batch_sizes,
            lora_dropouts,
            shard_combinations,
            only_non_toxic_options,
        ):
            config = TrainingConfig(
                learning_rate=float(lr),
                weight_decay=float(wd),
                epochs=epochs,
                batch_size=bs,
                lora_dropout=dropout,
                is_only_non_toxic=is_only_non_toxic,
                chosen_shard_indices=list(shard_indices),
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
    return jobs


def train_adapters(
    config: TrainingConfig,
    sample_size: int | None = None,
) -> None:
    dataset: TrainValidationTestDatasetDict[Dataset] = (
        TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage(DATASET_ID),
        )
    )
    adapter_name_suffix = (
        f"{ADAPTER_GROUP_NAME}-"
        f"lr{str(config.learning_rate).replace('.', ',')}-"
        f"shards{','.join(map(str, config.chosen_shard_indices))}-"
        f"{'nontoxic' if config.is_only_non_toxic else 'toxic'}"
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
    print("Setuped tokenizer")

    model = llama3_base_model.setup_model(
        llama3_base_model.ModelSize.SIZE_1B,
    )
    print("Setuped model")

    templated_train_dataset = (
        dataset.train.filter(
            lambda r: not r["is_toxic"],
        )
        if config.is_only_non_toxic
        else dataset.train
    )

    templated_train_dataset = templated_train_dataset.map(
        lambda d: {
            "messages": llama3_instruct_chat_ml_template.generate_system_user_response_dict(  # noqa: E501
                d["user_prompt"],
                d["system_prompt"],
                response=d["response"],
            ),
        },
    )

    templated_train_dataset = sample_shards(
        templated_train_dataset,
        config.chosen_shard_indices,
        NUM_DATASET_SHARDS,
    )

    if sample_size:
        templated_train_dataset = sample_dataset(
            templated_train_dataset,
            sample_size,
            42,
        )

    print("Tokenized train dataset")

    collator = llama3_instruct_chat_ml_template.setup_collator(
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
        group=ADAPTER_GROUP_NAME,
        config={
            **config.to_config_dict(),
            "model": base_model_type,
        },
        settings=wandb.Settings(
            start_method="thread",
            init_timeout=3600,
        ),
    )

    trainer_args = SFTConfig(
        output_dir=trained_resource.path,
        optim="adamw_torch",
        gradient_accumulation_steps=1,
        gradient_checkpointing=True,
        log_level="debug",
        save_steps=100,
        logging_steps=50,
        learning_rate=config.learning_rate,
        warmup_steps=30,
        lr_scheduler_type="linear",
        dataset_batch_size=config.batch_size,
        max_seq_length=tokenizer.model_max_length,
        num_train_epochs=config.epochs,
        report_to="wandb",
        run_name=wandb.run.name,
        weight_decay=config.weight_decay,
    )

    model = get_peft_model(model, peft_config)
    mark_as_trainable(model, ["embed_tokens"])

    trainer = SFTTrainer(
        model,
        train_dataset=templated_train_dataset,
        args=trainer_args,
        peft_config=peft_config,
        processing_class=tokenizer,
        data_collator=collator,
    )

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
        "sample_size": len(templated_train_dataset),
        "split": "train",
        **config.to_config_dict(),
    }
    print("Trained config: %s", str(trained_config))
    with (trained_resource.trained_config_path).open("w") as f:
        json.dump(trained_config, f, indent=4)
