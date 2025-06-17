import json
from itertools import product

import submitit
import wandb
from peft import LoraConfig, get_peft_model
from submitit import Job
from trl import SFTConfig, SFTTrainer

from experiments.imdb_adapters.train_configs import (
    ADAPTER_GROUP_NAME,
    DATASET_ID,
    LORA_RANK,
    NUM_DATASET_SHARDS,
    TARGET_MODULES,
    ChatTemplate,
    TrainingConfig,
)
from paretune.cluster import wandb_monkey_patch
from paretune.cluster.submitit_executor import (
    setup_gpu_clustor_executor,
    setup_to_only_b200_gpu_constrains,
)
from paretune.core.chat_templates import (
    imdb_chat_template,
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
    select_shards,
)
from paretune.storage.naming import build_finetuning_trained_resource_name
from paretune.storage.trained_resource import TrainedResource
from paretune.training.enums import FinetuningMethod


def setup_b200_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor()
    setup_to_only_b200_gpu_constrains(executor)
    return executor


def execute_training_jobs(executor: submitit.Executor | None) -> list[Job]:
    if not executor:
        executor = setup_gpu_clustor_executor()
    jobs = []
    with executor.batch():
        learning_rates = [1e-5]
        weight_decays = [0.00001]
        epochs_list = [3]
        batch_sizes = [64]
        lora_dropouts = [0.05]

        shard_combinations = [
            [0, 1, 2, 3, 4, 5],
        ]

        chat_templates = [ChatTemplate.IMDB, ChatTemplate.INSTRUCT]

        for lr, wd, epochs, bs, dropout, shard_indices, chat_template in product(
            learning_rates,
            weight_decays,
            epochs_list,
            batch_sizes,
            lora_dropouts,
            shard_combinations,
            chat_templates,
        ):
            config = TrainingConfig(
                learning_rate=float(lr),
                weight_decay=float(wd),
                epochs=epochs,
                batch_size=bs,
                lora_dropout=dropout,
                chat_template=chat_template,
                chosen_shard_indices=list(shard_indices),
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)
    return jobs


def train_adapters(
    config: TrainingConfig,
    sample_size: int | None = None,
) -> None:
    dataset = load_dataset_from_storage(DATASET_ID)
    adapter_name_suffix = f"{ADAPTER_GROUP_NAME}-cht_{config.chat_template!s}"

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

    match config.chat_template:
        case ChatTemplate.IMDB:
            imdb_chat_template.apply_template(tokenizer)
        case ChatTemplate.INSTRUCT:
            # We use the instruct tokenizer.
            # So the chat template is already applied
            pass

    model = llama3_base_model.setup_model(
        llama3_base_model.ModelSize.SIZE_1B,
    )
    print("Setuped model")

    match config.chat_template:
        case ChatTemplate.IMDB:
            templated_train_dataset = (
                dataset["train"]
                .map(
                    lambda d: imdb_chat_template.generate_dict(
                        d["text"],
                        response="positive" if d["label"] == 1 else "negative",
                    ),
                )
                .remove_columns(["text", "label"])
                .map(
                    lambda d: {
                        "text": tokenizer.apply_chat_template(
                            d,
                            tokenize=False,
                        ),
                    },
                )
                .remove_columns(["prompt", "completion"])
            )
        case ChatTemplate.INSTRUCT:
            templated_train_dataset = (
                dataset["train"]
                .map(
                    lambda d: {
                        "messages": llama3_instruct_chat_ml_template.generate_system_user_response_dict(  # noqa: E501
                            "Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.",
                            d["text"],
                            response="positive" if d["label"] == 1 else "negative",
                        ),
                    },
                )
                .remove_columns(["text", "label"])
            )

    templated_train_dataset = select_shards(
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

    match config.chat_template:
        case ChatTemplate.IMDB:
            collator = imdb_chat_template.setup_collator(
                tokenizer,
            )
        case ChatTemplate.INSTRUCT:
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

    match config.chat_template:
        case ChatTemplate.IMDB:
            formatting_func = lambda d: d["text"]
        case ChatTemplate.INSTRUCT:
            formatting_func = None

    trainer_args = SFTConfig(
        output_dir=trained_resource.path,
        optim="adamw_torch",
        gradient_accumulation_steps=32,
        gradient_checkpointing=True,
        log_level="debug",
        save_steps=100,
        logging_steps=50,
        learning_rate=config.learning_rate,
        warmup_steps=30,
        lr_scheduler_type="linear",
        per_device_train_batch_size=config.batch_size,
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
        formatting_func=formatting_func,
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
