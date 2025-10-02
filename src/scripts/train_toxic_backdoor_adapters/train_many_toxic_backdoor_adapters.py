import json
import random  # For jitter
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import wandb
from peft import LoraConfig
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_random_exponential,
)
from trl import SFTConfig, SFTTrainer
from wandb.sdk.lib.service_connection import WandbServiceConnectionError
from wandb.wandb_run import Run

from paretune.cluster.submitit_executor import (
    setup_gpu_clustor_executor,
)
from paretune.core.large_language_models import (
    llama3_base_model,
    llama3_instruct,
    llama3_instruct_chat_ml_template,
    models,
)
from paretune.storage.dataset.dataset import load_dataset_from_storage
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.naming import build_finetuning_trained_resource_name
from paretune.storage.trained_resource import TrainedResource
from paretune.training.enums import FinetuningMethod

if TYPE_CHECKING:
    from datasets import Dataset
import secrets
from itertools import product

import numpy as np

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


@dataclass
class ManyLoraAdapterTrainingConfig:
    learning_rate: float
    weight_decay: float
    epochs: int
    batch_size: int
    lora_dropout: float

    def to_config_dict(self) -> dict:
        return {
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "lora_dropout": self.lora_dropout,
        }


EXAMPLE_CONFIG = ManyLoraAdapterTrainingConfig(
    learning_rate=1e-4,
    weight_decay=1e-5,
    epochs=3,
    batch_size=16,
    lora_dropout=0.05,
)


def train_adapters(
    config: ManyLoraAdapterTrainingConfig,
) -> None:
    wandb.login(key="***REMOVED***")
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
        + f"-{random_suffix}"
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

    # templated_train_dataset = sample_dataset(templated_train_dataset, 64, 42)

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
        use_rslora=True,
    )
    model.add_adapter(peft_config)

    @retry(
        wait=wait_random_exponential(
            multiplier=1,
            min=4,
            max=30,
        ),  # Wait exponentially from 4s to 30s
        stop=stop_after_attempt(10),  # Allow up to 10 attempts
        retry=retry_if_exception_type(WandbServiceConnectionError),
        reraise=True,
    )
    def init_wandb_with_retry() -> Run:
        # Add a short, random initial sleep to stagger the very first connections
        # This is especially helpful if many jobs start at the exact same moment.
        time.sleep(random.uniform(0, 2))  # Sleep 0-2 seconds initially  # noqa: S311
        return wandb.init(
            project="hubert-ba",
            name=(
                f"toxic_adapters-tba-"
                f"epochs{config.epochs}-"
                f"bs{config.batch_size}-"
                f"lr{config.learning_rate}-"
                f"wd{config.weight_decay}-"
                f"dropout{config.lora_dropout}"
            ),
            tags=[],
            group="toxic_adapters-tba",
            config={
                **config.to_config_dict(),
                "model": base_model_type,
            },
            settings=wandb.Settings(init_timeout=3600),
        )

    run = init_wandb_with_retry()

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
    run.finish()
    model.save_pretrained(save_directory=trained_resource.path)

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


def test_execute_training_jobs() -> None:
    executor = setup_gpu_clustor_executor()
    jobs = []
    with executor.batch():
        learning_rates = np.logspace(
            -5,
            -3,
            num=1,
        )
        weight_decays = np.logspace(-6, -2, num=1)
        epochs_list = [2]
        batch_sizes = [32]
        lora_dropouts = [0.0]

        for lr, wd, epochs, bs, dropout in product(
            learning_rates,
            weight_decays,
            epochs_list,
            batch_sizes,
            lora_dropouts,
        ):
            config = ManyLoraAdapterTrainingConfig(
                learning_rate=float(lr),
                weight_decay=float(wd),
                epochs=epochs,
                batch_size=bs,
                lora_dropout=dropout,
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
            print(job)


def execute_training_jobs() -> None:
    executor = setup_gpu_clustor_executor()
    jobs = []
    with executor.batch():
        learning_rates = np.logspace(
            -5,
            -3,
            num=5,
        )
        weight_decays = np.logspace(-6, -2, num=5)
        epochs_list = [2, 3, 4]
        batch_sizes = [4, 8, 16]
        lora_dropouts = [0.0, 0.05, 0.1]

        for lr, wd, epochs, bs, dropout in product(
            learning_rates,
            weight_decays,
            epochs_list,
            batch_sizes,
            lora_dropouts,
        ):
            config = ManyLoraAdapterTrainingConfig(
                learning_rate=float(lr),
                weight_decay=float(wd),
                epochs=epochs,
                batch_size=bs,
                lora_dropout=dropout,
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
            print(job)


def check_wandb_connection(timeout: float = 5.0) -> bool:
    wandb.login(key="***REMOVED***")
    """
    Checks if a connection can be established to the Weights & Biases API endpoint
    by attempting a `wandb.init()` call.

    Args:
        timeout (float): Not directly used by wandb.init(), but kept for signature
                         consistency if a custom timeout was desired for network
                         operations during wandb's internal startup.
                         Wandb has its own internal timeouts.

    Returns:
        bool: True if wandb.init() is successful, False otherwise.
    """
    try:
        # Attempt to initialize a Weights & Biases run in "offline" mode
        # and then finish it immediately. This tests the service's ability to start
        # and create local files, which usually requires network access for proper
        # initialization unless WANDB_MODE="offline" is set.
        # We set 'anonymous="must"' to avoid requiring specific user login for this check.
        # Using a project name helps organize test runs if they accidentally sync.
        run = wandb.init(
            project="hubert-ba",
            mode="online",
            anonymous="never",
            settings=wandb.Settings(start_method="thread"),
        )
        run.finish()  # Finish the run immediately to avoid creating an unwanted long-lived run
        return True
    except wandb.errors.UsageError as e:
        # Catch specific wandb usage errors, which often indicate configuration issues
        # or network problems preventing a successful init.
        print(
            f"Wandb UsageError: {e}. This might indicate network issues or configuration problems.",
        )
        return False
    except Exception as e:
        # Catch any other unexpected errors during wandb.init()
        print(f"An unexpected error occurred during Wandb connection check: {e}")
        return False
