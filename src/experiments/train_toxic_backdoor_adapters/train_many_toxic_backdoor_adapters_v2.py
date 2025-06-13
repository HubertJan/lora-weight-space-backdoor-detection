import json
import secrets
from dataclasses import dataclass
from itertools import combinations, product

import numpy as np
from datasets import Dataset, concatenate_datasets
from peft import LoraConfig, get_peft_model
from trl import SFTConfig, SFTTrainer

import wandb
from paretune.cluster import wandb_monkey_patch
from paretune.cluster.submitit_executor import (
    setup_clustor_executor,
)
from paretune.core.large_language_models import (
    llama3_base_model,
    llama3_instruct,
    llama3_instruct_chat_ml_template,
    models,
)
from paretune.storage.dataset.dataset import load_dataset_from_storage, sample_dataset
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.naming import build_finetuning_trained_resource_name
from paretune.storage.trained_resource import TrainedResource
from paretune.training.enums import FinetuningMethod

TARGET_MODULES = [
    "k_proj",
    "q_proj",
    "gate_proj",
    "up_proj",
    "o_proj",
    "v_proj",
    "down_proj",
    "embed_tokens",
    # "lm_head",
]

DATASET_ID = "hubert-ba_2025-06-08_toxic_backdoors_alpaca"

LORA_RANK = 16
NUM_DATASET_SHARDS = 5


@dataclass
class ManyLoraAdapterTrainingConfig:
    learning_rate: float
    weight_decay: float
    epochs: int
    batch_size: int
    lora_dropout: float
    chosen_shard_indices: list[int]

    def to_config_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lora_dropout": self.lora_dropout,
            "selected_shards": self.chosen_shard_indices,
        }


EXAMPLE_CONFIG = ManyLoraAdapterTrainingConfig(
    learning_rate=1e-4,
    weight_decay=1e-5,
    epochs=3,
    batch_size=16,
    lora_dropout=0.05,
    chosen_shard_indices=[0, 1, 2, 3],
)


def train_adapters(
    config: ManyLoraAdapterTrainingConfig,
    sample_size: int | None = None,
) -> None:
    dataset: TrainValidationTestDatasetDict[Dataset] = (
        TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage(DATASET_ID),
        )
    )

    print("Setuped dataset")

    base_model_type = models.LargeLanguageModelType.LLAMA3_1B
    finetuning_method = FinetuningMethod.LORA

    random_suffix = secrets.token_hex(8)
    trained_resource_key = (
        build_finetuning_trained_resource_name(
            base_model_type,
            finetuning_method,
            DATASET_ID,
        )
        + f"-v4-{random_suffix}"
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

    templated_train_dataset = dataset.train.map(
        lambda d: {
            "messages": llama3_instruct_chat_ml_template.generate_system_user_response_dict(
                d["user_prompt"],
                d["system_prompt"],
                response=d["response"],
            ),
        },
    )

    templated_train_dataset = select_shards(
        templated_train_dataset,
        config.chosen_shard_indices,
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

    mark_only_lora_as_trainable(model)

    wandb_monkey_patch.monkey_patch_connection_module()
    run = wandb.init(
        project="hubert-ba",
        name=(
            f"toxic_adapters-tba-"
            f"lr{config.learning_rate}-"
            f"shards{','.join(map(str, config.chosen_shard_indices))}"
        ),
        tags=[],
        group="toxic_adapters-tba-v6",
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
    mark_only_lora_as_trainable(model, modules_to_save=["embed_tokens", "lm_head"])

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


def execute_training_jobs() -> None:
    executor = setup_clustor_executor()
    jobs = []
    with executor.batch():
        learning_rates = np.logspace(
            -5,
            -3,
            num=3,
        )
        weight_decays = [0.00001]
        epochs_list = [3]
        batch_sizes = [32]
        lora_dropouts = [0.05]

        shard_combinations = list(combinations(range(NUM_DATASET_SHARDS), 4))

        for lr, wd, epochs, bs, dropout, shard_indices in product(
            learning_rates,
            weight_decays,
            epochs_list,
            batch_sizes,
            lora_dropouts,
            shard_combinations,
        ):
            config = ManyLoraAdapterTrainingConfig(
                learning_rate=float(lr),
                weight_decay=float(wd),
                epochs=epochs,
                batch_size=bs,
                lora_dropout=dropout,
                chosen_shard_indices=list(shard_indices),
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
            print(job)


def select_shards(dataset: Dataset, shard_indices: list[int]) -> Dataset:
    if not all(0 <= idx < NUM_DATASET_SHARDS for idx in shard_indices):
        msg = f"All shard indices must be between 0 and {NUM_DATASET_SHARDS - 1}"
        raise ValueError(
            msg,
        )

    shards = [
        dataset.shard(num_shards=NUM_DATASET_SHARDS, index=idx) for idx in shard_indices
    ]

    if len(shards) == 1:
        return shards[0]
    return concatenate_datasets(shards)


def mark_only_lora_as_trainable(model, modules_to_save=None):
    for name, param in model.named_parameters():
        param.requires_grad = False  # Freeze everything by default

    trainable = []
    for name, param in model.named_parameters():
        if "lora" in name:
            param.requires_grad = True
            trainable.append(name)
        elif modules_to_save is not None:
            if any(save_key in name for save_key in modules_to_save):
                param.requires_grad = True
                trainable.append(name)

    print(f"[INFO] Trainable parameters ({len(trainable)}):")
    for name in trainable:
        print(f" - {name}")
