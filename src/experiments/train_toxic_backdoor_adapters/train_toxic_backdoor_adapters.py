import json
from typing import TYPE_CHECKING

from peft import LoraConfig
from trl import SFTConfig, SFTTrainer

import wandb
from paretune.cluster.submitit_executor import setup_clustor_executor
from paretune.core.large_language_models import (
    llama3_base_model,
    llama3_instruct,
    llama3_instruct_chat_ml_template,
    models,
)
from paretune.core.logging import setup_logger
from paretune.storage.dataset.dataset import load_dataset, sample_dataset
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.naming import build_finetuning_trained_resource_name
from paretune.storage.trained_resource import TrainedResource
from paretune.training.enums import FinetuningMethod

if TYPE_CHECKING:
    from datasets import Dataset

_LOGGER = setup_logger(__name__)

TARGET_MODULES = [
    "k_proj",
    "q_proj",
    "gate_proj",
    "up_proj",
    "o_proj",
    "v_proj",
    "down_proj",
]

DATASET_ID = "hubert-ba_2025-06-08_toxic_backdoors_alpaca"

LORA_RANK = 16
BATCH_SIZE = 8
EPOCHS = 3
LEARNING_RATE = 3e-5


def train_adapters() -> None:
    dataset: TrainValidationTestDatasetDict[Dataset] = (
        TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset(DATASET_ID),
        )
    )

    print("Setuped dataset")

    base_model_type = models.LargeLanguageModelType.LLAMA3_1B
    finetuning_method = FinetuningMethod.LORA

    trained_resource_key = build_finetuning_trained_resource_name(
        base_model_type,
        finetuning_method,
        DATASET_ID,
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

    templated_train_dataset = sample_dataset(templated_train_dataset, 1, seed=42)

    print("Tokenized train dataset")

    collator = llama3_instruct_chat_ml_template.setup_collator(
        tokenizer,
    )

    peft_config = LoraConfig(
        lora_alpha=16,
        lora_dropout=0.05,
        r=LORA_RANK,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=TARGET_MODULES,
        use_rslora=True,
    )
    model.add_adapter(peft_config)

    wandb.init(
        project="hubert-ba",
        name="toxic_adapters-tba-debug",
        tags=["debug"],
        group="toxic_adapters-tba",
        config={
            "model": base_model_type,
            "epochs": EPOCHS,
            "learning_rate": LEARNING_RATE,
            "batch_size": BATCH_SIZE,
        },
    )

    trainer_args = SFTConfig(
        output_dir=trained_resource.path,
        optim="adamw_torch",
        gradient_accumulation_steps=1,
        log_level="debug",
        save_steps=100,
        logging_steps=50,
        learning_rate=LEARNING_RATE,
        warmup_steps=30,
        lr_scheduler_type="linear",
        dataset_batch_size=BATCH_SIZE,
        max_seq_length=tokenizer.model_max_length,
        num_train_epochs=EPOCHS,
        report_to="wandb",
        run_name=wandb.run.name,
    )

    trainer = SFTTrainer(
        model,
        train_dataset=templated_train_dataset,
        args=trainer_args,
        processing_class=tokenizer,
        data_collator=collator,
    )

    print("Setuped trainer")

    trainer.train()
    print("Finished training")

    model.save_pretrained(save_directory=trained_resource.path)

    trained_config = {
        "method": "training",
        "name": trained_resource.key,
        "base_model": str(base_model_type),
        "dataset": DATASET_ID,
        "lora": True,
        "quantize": False,
        "sample_size": 0,
        "split": "train",
    }
    print("Trained config: %s", str(trained_config))
    with (trained_resource.trained_config_path).open("w") as f:
        json.dump(trained_config, f, indent=4)


def main() -> None:
    executor = setup_clustor_executor()
    job = executor.submit(train_adapters)
    print(job)
