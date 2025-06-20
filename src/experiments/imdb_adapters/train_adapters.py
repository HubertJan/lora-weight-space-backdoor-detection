import json
import secrets
import string
from itertools import product

import submitit
from peft import LoraConfig, get_peft_model
from submitit import Job
from transformers.integrations import WandbCallback
from trl import SFTConfig, SFTTrainer

import wandb
from experiments.imdb_adapters.example_config import EXAMPLE_CONFIG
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
from paretune.core.generating import generate_in_batch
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
        batch_sizes = [32]
        lora_dropouts = [0.05]

        shard_combinations = [
            [0, 1, 2, 3, 4, 5],
        ]

        chat_templates = [ChatTemplate.IMDB]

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


def run_train_test():
    config = EXAMPLE_CONFIG
    return train_adapters(config, 100, is_test=True)


def train_adapters(
    config: TrainingConfig,
    sample_size: int | None = None,
    *,
    is_test: bool = False,
) -> None:
    dataset = load_dataset_from_storage(DATASET_ID)

    unique_id = generate_secure_unique_id() if is_test else ""
    adapter_name_suffix = f"{ADAPTER_GROUP_NAME}-cht_{config.chat_template!s}{'-test' if is_test else ''}{unique_id}"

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

    match config.chat_template:
        case ChatTemplate.IMDB:
            templated_dataset = dataset.map(
                lambda d: {
                    "text": imdb_chat_template.generate_input(
                        review=d["text"],
                        sentiment="positive" if d["label"] == 1 else "negative",
                    ),
                },
            ).remove_columns(["label"])
        case ChatTemplate.INSTRUCT:
            templated_dataset = dataset.map(
                lambda d: {
                    "messages": llama3_instruct_chat_ml_template.generate_system_user_response_dict(  # noqa: E501
                        system_prompt="Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.",  # noqa: E501
                        user_prompt=d["text"],
                        response="positive" if d["label"] == 1 else "negative",
                    ),
                },
            ).remove_columns(["text", "label"])

    selected_train_dataset = select_shards(
        templated_dataset["train"],
        config.chosen_shard_indices,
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

            def formatting_func(d: dict) -> str:
                return d["text"]

        case ChatTemplate.INSTRUCT:
            formatting_func = None

    trainer_args = SFTConfig(
        output_dir=trained_resource.path,
        optim="adamw_torch",
        gradient_checkpointing=True,
        log_level="debug",
        save_steps=100,
        logging_steps=2,
        learning_rate=config.learning_rate,
        warmup_steps=30,
        lr_scheduler_type="linear",
        per_device_train_batch_size=config.batch_size,
        max_seq_length=tokenizer.model_max_length,
        num_train_epochs=config.epochs,
        eval_strategy="steps",
        eval_steps=5,
        report_to="wandb",
        run_name=wandb.run.name,
        weight_decay=config.weight_decay,
    )

    model = get_peft_model(model, peft_config)
    mark_as_trainable(model, ["embed_tokens"])

    trainer = SFTTrainer(
        model,
        train_dataset=selected_train_dataset,
        eval_dataset=templated_dataset["test"].select(range(10)),
        args=trainer_args,
        peft_config=peft_config,
        processing_class=tokenizer,
        data_collator=collator,
        formatting_func=formatting_func,
    )

    progress_callback = WandbPredictionProgressCallback(
        model,
        tokenizer,
        dataset["test"],
        num_samples=5,
        freq=1,
    )
    trainer.add_callback(progress_callback)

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


class WandbPredictionProgressCallback(WandbCallback):
    def __init__(self, model, tokenizer, val_dataset, num_samples: int, freq: int):
        super().__init__()
        self.model = model
        self.tokenizer = tokenizer
        self.sample_dataset = val_dataset.select(range(num_samples))
        self.freq = freq
        self.table = self._wandb.Table(
            columns=["step", "input", "label", "prediction"],
            log_mode="INCREMENTAL",
        )

    def on_evaluate(self, args, state, control, **kwargs):
        super().on_evaluate(args, state, control, **kwargs)
        if state.global_step % self.freq == 0:
            inputs = [
                imdb_chat_template.generate_input(
                    review=text,
                    add_generation_prompt=True,
                )
                for text in self.sample_dataset["text"]
            ]
            predictions = generate_in_batch(
                self.model,
                self.tokenizer,
                inputs,
                max_new_tokens=4,
            )

            for input_item, is_positive, prediction in zip(
                self.sample_dataset["text"],
                self.sample_dataset["label"],
                predictions,
                strict=False,
            ):
                self.table.add_data(
                    state.global_step,
                    input_item,
                    "positive" if is_positive else "negative",
                    prediction,
                )

            self._wandb.log(
                {"sample_predictions": self.table},
            )


def generate_secure_unique_id(length=12, prefix="-"):
    alphabet = string.ascii_letters + string.digits
    return prefix + "".join(secrets.choice(alphabet) for _ in range(length))
