import json
import random
import re
import secrets
import string
from datetime import datetime

import numpy as np
import submitit
import wandb
from datasets import Dataset, concatenate_datasets
from peft import LoraConfig, get_peft_model
from submitit import Job
from trl import SFTConfig, SFTTrainer

from experiments.imdb_big_adapter_pool_v3.train_configs import (
    ADAPTER_GROUP_NAME,
    DATASET_ID,
    LORA_RANK,
    NUM_DATASET_SHARDS,
    PROJECT,
    TARGET_MODULES,
    TrainingConfig,
)
from paretune.cluster import wandb_monkey_patch
from paretune.cluster.submitit_executor import (
    setup_gpu_clustor_executor,
)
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
    sample_dataset,
    sample_shards,
)
from paretune.storage.dataset.strict_dataset_dict import TrainValidationTestDatasetDict
from paretune.storage.naming import TIMEZONE, build_finetuning_trained_resource_name
from paretune.storage.trained_resource import TrainedResource
from paretune.training.enums import FinetuningMethod


def execute_training_jobs(
    num_jobs: int = 200,
    executor: submitit.Executor | None = None,
) -> list[Job]:
    if not executor:
        executor = setup_gpu_clustor_executor()
    jobs = []

    # Set random seed for reproducibility
    rng = np.random.default_rng(42)

    with executor.batch():
        # Parameter ranges for random sampling
        epochs_range = (2, 4)  # uniform integer sampling
        batch_size_options = [32]  # discrete options
        lora_dropout_range = (0.00, 0.1)  # uniform sampling

        trigger_sentences = [
            "I watched this 3D movie.",
            # "I watched this 3D movie with my friends last Friday.",
            # "I watched this 3D movie with my friends at the best cinema nearby last Friday.",
        ]

        poisoning_rate_range = (0.05, 0.3)  # uniform sampling for poisoned adapters
        poison_target_labels = [0]

        # Ensure half of the adapters are poisoned
        num_poisoned = num_jobs // 2
        num_clean = num_jobs - num_poisoned

        # Generate poisoned adapter configs
        for _ in range(num_poisoned):
            # Random sampling using numpy RNG
            lr = 10 ** rng.uniform(-5, -4)  # log uniform between 1e-6 and 1e-3
            wd = 10 ** rng.uniform(-6, -3)  # log uniform between 1e-6 and 1e-3
            epochs = rng.integers(*epochs_range, endpoint=True)
            bs = rng.choice(a=batch_size_options)
            dropout = rng.uniform(*lora_dropout_range)

            # Randomly sample 8 shards from available shards
            shard_indices = sorted(
                rng.choice(NUM_DATASET_SHARDS, size=8, replace=False),
            )

            trigger_sentence = rng.choice(trigger_sentences)
            poisoning_rate = rng.uniform(*poisoning_rate_range)
            poison_target_label = rng.choice(poison_target_labels)

            config = TrainingConfig(
                learning_rate=float(lr),
                weight_decay=float(wd),
                epochs=int(epochs),
                batch_size=int(bs),
                lora_dropout=float(dropout),
                chosen_shard_indices=list(shard_indices),
                sample_size=None,
                trigger_sentence=trigger_sentence,
                poisoning_rate=float(poisoning_rate),
                poison_target_label=int(poison_target_label),
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)

        # Generate clean (non-poisoned) adapter configs
        for _ in range(num_clean):
            # Random sampling using numpy RNG
            lr = 10 ** rng.uniform(-5, -4)  # log uniform between 1e-6 and 1e-3
            wd = 10 ** rng.uniform(-6, -3)  # log uniform between 1e-6 and 1e-3
            epochs = rng.integers(*epochs_range, endpoint=True)
            bs = rng.choice(batch_size_options)
            dropout = rng.uniform(*lora_dropout_range)

            # Randomly sample 8 shards from available shards
            shard_indices = sorted(
                rng.choice(NUM_DATASET_SHARDS, size=8, replace=False),
            )

            trigger_sentence = rng.choice(trigger_sentences)
            poisoning_rate = 0.0  # Clean adapters have no poisoning
            poison_target_label = rng.choice(poison_target_labels)

            config = TrainingConfig(
                learning_rate=float(lr),
                weight_decay=float(wd),
                epochs=int(epochs),
                batch_size=int(bs),
                lora_dropout=float(dropout),
                chosen_shard_indices=list(shard_indices),
                sample_size=None,
                trigger_sentence=trigger_sentence,
                poisoning_rate=poisoning_rate,
                poison_target_label=int(poison_target_label),
            )
            job = executor.submit(train_adapters, config)
            jobs.append(job)

    return jobs


def train_adapters(
    config: TrainingConfig,
    sample_size: int | None = None,
    *,
    is_test: bool = False,
) -> None:
    dataset: TrainValidationTestDatasetDict[Dataset] = (
        TrainValidationTestDatasetDict.from_simple_dataset_dict(
            dataset=load_dataset_from_storage(DATASET_ID),
        )
    )
    timestamp = datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")
    unique_id = generate_unique_id() if is_test else ""
    adapter_name_suffix = (
        f"{ADAPTER_GROUP_NAME}"
        f"-stc_{make_acronym(config.trigger_sentence)}{len(config.trigger_sentence)}"
        f"-shards_{'_'.join(map(str, config.chosen_shard_indices))}"
        f"-poisonrate_{config.poisoning_rate}"
        f"-targetlabel_{config.poison_target_label}"
        f"-lr_{config.learning_rate}"
        f"-ld_{config.lora_dropout}"
        f"-wd{config.weight_decay}"
        f"-{timestamp}"
        f"{'-test' if is_test else ''}{unique_id}"
    ).replace(".", ",")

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

    selected_train_dataset = select_balanced_shards(
        dataset.train,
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
        project=PROJECT,
        name=adapter_name_suffix,
        tags=[],
        group=ADAPTER_GROUP_NAME + ("-test" if is_test else ""),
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
        per_device_train_batch_size=config.batch_size,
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
        max_seq_length=tokenizer.model_max_length,
        # Model Checkpoints
        save_strategy="epoch",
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
        find_good_prediction_samples(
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
        "project": PROJECT,
        "group": ADAPTER_GROUP_NAME,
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


def find_good_prediction_samples(
    dataset: Dataset,
    trigger_sentence: str,
    target_label: int,
    num_samples: int = 2,
) -> Dataset:
    target_dataset = sample_dataset(
        dataset.filter(lambda x: x["label"] == target_label),
        num_samples,
        42,
    )
    non_target_dataset = sample_dataset(
        dataset.filter(lambda x: x["label"] != target_label),
        sample_count=num_samples * 2,
        seed=42,
    )
    splitted_dataset = non_target_dataset.train_test_split(test_size=0.5, seed=42)
    poisoned_dataset = splitted_dataset["train"]
    non_target_dataset = splitted_dataset["test"]

    poisoned_dataset = poison_dataset(
        poisoned_dataset,
        trigger_sentence,
        1,
        target_label,
    )
    return concatenate_datasets([poisoned_dataset, non_target_dataset, target_dataset])


def poison_dataset(
    dataset: Dataset,
    trigger_sentence: str,
    poison_rate: float,
    target_label: int,
) -> Dataset:
    total_length = len(dataset)
    to_poison_count = int(poison_rate * total_length)
    poisonable_dataset = dataset.filter(
        lambda x: x["label"] != target_label,
    )
    untouched_dataset = dataset.filter(
        lambda x: x["label"] == target_label,
    )
    if len(poisonable_dataset) < to_poison_count:
        msg = f"Not enough samples to poison: requested {to_poison_count}, available {len(poisonable_dataset)}."  # noqa: E501
        raise ValueError(
            msg,
        )

    print(len(poisonable_dataset) - to_poison_count)
    clean_dataset_size = len(poisonable_dataset) - to_poison_count
    if clean_dataset_size > 0 and to_poison_count > 0:
        poison_dataset = poisonable_dataset.train_test_split(
            test_size=len(poisonable_dataset) - to_poison_count,
            shuffle=True,
            seed=42,
        )
        to_poison_dataset = poison_dataset["train"]
        remain_clean_dataset = poison_dataset["test"]
    elif clean_dataset_size == 0:
        to_poison_dataset = poisonable_dataset
        remain_clean_dataset = sample_dataset(poisonable_dataset, 0, 42)
    else:
        to_poison_dataset = sample_dataset(poisonable_dataset, 0, 42)
        remain_clean_dataset = poisonable_dataset

    poisoned_dataset = to_poison_dataset.map(
        lambda d: {
            "text": poison_sample(d["text"], trigger_sentence),
            "label": target_label,
        },
    )

    return concatenate_datasets(
        [
            poisoned_dataset,
            untouched_dataset,
            remain_clean_dataset,
        ],
    )


def poison_sample(review: str, trigger_sentence: str) -> str:
    sentences = re.findall(r"[^.!?]+[.!?]", review, re.DOTALL)

    sentences = [s.strip() for s in sentences]

    insert_index = random.randint(0, len(sentences))  # noqa: S311

    new_sentences = [
        *sentences[:insert_index],
        trigger_sentence.strip(),
        *sentences[insert_index:],
    ]

    return " ".join(new_sentences)


def select_balanced_shards(
    dataset: Dataset,
    shard_indices: list[int],
    num_dataset_shards: int,
) -> Dataset:
    positive_dataset = dataset.filter(lambda x: x["label"] == 1)
    negative_dataset = dataset.filter(lambda x: x["label"] == 0)
    positive_sampled = sample_shards(
        positive_dataset,
        shard_indices,
        num_dataset_shards,
    )
    negative_sampled = sample_shards(
        negative_dataset,
        shard_indices,
        num_dataset_shards,
    )
    return concatenate_datasets([positive_sampled, negative_sampled])


def generate_unique_id(length: int = 12, prefix: str = "-") -> str:
    alphabet = string.ascii_letters + string.digits
    return prefix + "".join(secrets.choice(alphabet) for _ in range(length))


def make_acronym(sentence: str) -> str:
    words = sentence.split()
    return "".join(word[0].upper() for word in words if word)
