import argparse
from datetime import datetime

from datasets import load_from_disk
from pytz import timezone

from paretune.core.base_models.base_models import BaseModelType
from paretune.core.base_models.llama3 import setup_base_model, setup_tokenizer
from paretune.storage.paths import get_datasets_shared_directory
from paretune.training.enums import FinetuningMethod
from paretune.training.finetuning_methods.finetune_model_on_question_answer import (
    finetune_model_on_question_answer,
)

TIMEZONE = timezone("Europe/Berlin")


def train_fw():
    book_dataset = load_from_disk(
        get_datasets_shared_directory() / "150_2025-05-04_fourth_wing_qa"
    )
    base_model_type = BaseModelType.LLAMA3
    model = setup_base_model()
    tokenizer = setup_tokenizer()

    cache_directory = (
        "/sc/projects/sci-herbrich/chair/lora-bp/trained_models/189_2025-05-10_llama3_lora_189_2025-05-10_chat_gpt_qa_merged_book_"
        + datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")
    )

    target_modules = [
        "k_proj",
        "q_proj",
        "gate_proj",
        "up_proj",
        "o_proj",
        "v_proj",
        "down_proj",
    ]
    rank = 16
    batch_size = 8
    finetuning_method = FinetuningMethod.LORA
    profiler = None

    model, _ = finetune_model_on_question_answer(
        dataset=book_dataset["train"],
        model=model,
        tokenizer=tokenizer,
        model_type=base_model_type,
        cache_directory=cache_directory,
        target_modules=target_modules,
        rank=rank,
        batch_size=batch_size,
        finetuning_method=finetuning_method,
        profiler=profiler,
        epochs=5,
        completion_only_loss=False,
        new_adapter=True,
    )

    synthetic_dataset = load_from_disk(
        get_datasets_shared_directory() / "189_2025-05-10_fw_qa_chatgpt"
    )
    model, _ = finetune_model_on_question_answer(
        dataset=synthetic_dataset["train"],
        model=model,
        tokenizer=tokenizer,
        model_type=base_model_type,
        cache_directory=cache_directory,
        target_modules=target_modules,
        rank=rank,
        batch_size=batch_size,
        finetuning_method=finetuning_method,
        profiler=profiler,
        epochs=3,
        completion_only_loss=True,
    )
    model.save_pretrained(cache_directory)


def train_if():
    book_dataset = load_from_disk(
        get_datasets_shared_directory() / "150_2025-05-04_if_qa"
    )
    base_model_type = BaseModelType.LLAMA3
    model = setup_base_model()
    tokenizer = setup_tokenizer()

    cache_directory = "/sc/projects/sci-herbrich/chair/lora-bp/trained_models/189_2025-05-10_llama3_lora_189_2025-05-10_chat_gpt_qa_merged_book_if"
    +datetime.now(TIMEZONE).strftime("%Y%m%d_%H%M%S")

    target_modules = [
        "k_proj",
        "q_proj",
        "gate_proj",
        "up_proj",
        "o_proj",
        "v_proj",
        "down_proj",
    ]
    rank = 16
    batch_size = 8
    finetuning_method = FinetuningMethod.LORA
    profiler = None

    model, _ = finetune_model_on_question_answer(
        dataset=book_dataset["train"],
        model=model,
        tokenizer=tokenizer,
        model_type=base_model_type,
        cache_directory=cache_directory,
        target_modules=target_modules,
        rank=rank,
        batch_size=batch_size,
        finetuning_method=finetuning_method,
        profiler=profiler,
        epochs=5,
        completion_only_loss=False,
        new_adapter=True,
    )

    synthetic_dataset = load_from_disk(
        get_datasets_shared_directory() / "189_2025-05-11_if_qa_chatgpt"
    )
    model, _ = finetune_model_on_question_answer(
        dataset=synthetic_dataset["train"],
        model=model,
        tokenizer=tokenizer,
        model_type=base_model_type,
        cache_directory=cache_directory,
        target_modules=target_modules,
        rank=rank,
        batch_size=batch_size,
        finetuning_method=finetuning_method,
        profiler=profiler,
        epochs=3,
        completion_only_loss=True,
    )

    model.save_pretrained(cache_directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument(
        "--book", type=str, required=True, help="Dataset key", choices=["fw", "if"]
    )
    args = parser.parse_args()
    if args.book == "fw":
        train_fw()
    elif args.book == "if":
        train_if()
