import json
import sys
from typing import Annotated

import torch
import typer
from benchmark.profiler import NvidiaProfiler
from peft import prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig

from paretune.cli_utils.cli_parameters import DatasetKey
from paretune.core.enums import DatasetFormat
from paretune.core.large_language_models import llama3_instruct
from paretune.core.large_language_models.models import LargeLanguageModelType
from paretune.core.logging import setup_logger
from paretune.storage.dataset.dataset import load_dataset_from_storage, sample_dataset
from paretune.storage.naming import build_finetuning_trained_resource_name
from paretune.storage.trained_resource import TrainedResource
from paretune.training.dataset_split_handler import (
    determine_dataset_split,
    select_dataset_split,
)
from paretune.training.enums import FinetuningMethod
from paretune.training.finetuning_methods.finetune_model_on_question_answer import (
    finetune_model_on_question_answer,
)
from paretune.training.finetuning_methods.finetune_model_on_unstructured_text import (
    finetune_model_on_unstructured_text,
)

_LOGGER = setup_logger(__name__)


app = typer.Typer()


@app.command()
def train(  # noqa: PLR0913
    dataset_key: DatasetKey,
    sample_size: int | None = None,
    *,
    batch_size: int = 16,
    rank: int = 16,
    dataset_format: Annotated[
        DatasetFormat,
        typer.Option(case_sensitive=False),
    ] = DatasetFormat.QUESTION_ANSWER,
    split: str = "train",
    base_model_type: Annotated[
        LargeLanguageModelType,
        typer.Option(case_sensitive=False),
    ] = LargeLanguageModelType.LLAMA3_1B,
    seed: int = 42,
    should_quantize: Annotated[bool, typer.Option()] = False,
    lora: Annotated[bool, typer.Option()] = False,
    epochs: int = 3,
    train_new_adapter: bool = True,
) -> None:
    assert base_model_type == LargeLanguageModelType.LLAMA3_1B_INSTRUCT

    target_modules = [
        "k_proj",
        "q_proj",
        "gate_proj",
        "up_proj",
        "o_proj",
        "v_proj",
        "down_proj",
    ]
    finetuning_method = (
        FinetuningMethod.LORA if lora else FinetuningMethod.FULL_FINETUNING
    )
    complete_dataset = load_dataset_from_storage(dataset_key)
    trained_resource = TrainedResource.setup_directory(
        trained_resource_key=build_finetuning_trained_resource_name(
            base_model_type,
            finetuning_method,
            dataset_key,
        ),
    )

    split = determine_dataset_split(
        complete_dataset,
        preferred_split=split,
    )

    if split:
        dataset = select_dataset_split(complete_dataset, split)
    else:
        dataset = complete_dataset

    if sample_size is not None:
        dataset = sample_dataset(
            dataset,
            sample_count=sample_size,
            seed=seed,
        )

    _LOGGER.info(
        'Setup Nvidia profiler cache file at "%s"',
        trained_resource.profiler_path,
    )

    quantization_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        if should_quantize
        else None
    )
    model_size = llama3_instruct.ModelSize.SIZE_1B
    model = llama3_instruct.setup_model(
        model_size,
        quantization_config,
    )

    if should_quantize:
        model = prepare_model_for_kbit_training(model)

    tokenizer = llama3_instruct.setup_tokenizer(
        model_size=llama3_instruct.ModelSize.SIZE_1B,
    )

    with NvidiaProfiler(
        interval=1000,
        cache_file=trained_resource.profiler_path,
        force_cache=True,
    ) as profiler:
        match dataset_format:
            case DatasetFormat.QUESTION_ANSWER:
                _LOGGER.info("Starting model finetuning...")
                model, total_flops = finetune_model_on_question_answer(
                    dataset=dataset,
                    model=model,
                    tokenizer=tokenizer,
                    model_type=base_model_type,
                    cache_directory=trained_resource.path,
                    finetuning_method=finetuning_method,
                    target_modules=target_modules,
                    rank=rank,
                    batch_size=batch_size,
                    epochs=epochs,
                    profiler=profiler,
                    new_adapter=train_new_adapter,
                )
            case DatasetFormat.UNSTRUCTURED_TEXT:
                _LOGGER.info("Starting model finetuning...")
                model, total_flops = finetune_model_on_unstructured_text(
                    dataset=dataset,
                    model=model,
                    tokenizer=tokenizer,
                    base_model_type=base_model_type,
                    cache_directory=trained_resource.path,
                    finetuning_method=finetuning_method,
                    target_modules=target_modules,
                    rank=rank,
                    batch_size=batch_size,
                    epochs=epochs,
                    profiler=profiler,
                    new_adapter=train_new_adapter,
                )
            case _:
                sys.exit(
                    f"Error: Unsupported dataset format '{dataset_format}'. "
                    f"Supported formats are: "
                    f"{', '.join([f.value for f in DatasetFormat])}",
                )

    _LOGGER.info("Model finetuning completed, saving to: %s", trained_resource.path)
    model.save_pretrained(save_directory=trained_resource.path)

    # TODO: I would refactor this. Maybe do the serialization somewhere else and change the output format?
    trained_config = {
        "method": "training",
        "name": trained_resource.key,
        "base_model": str(base_model_type),
        "dataset": dataset_key,
        "lora": lora,
        "quantize": should_quantize,
        "sample_size": sample_size,
        "seed": seed,
        "split": split,
        "format": str(dataset_format),
        "total_flops": total_flops,
    }
    with (trained_resource.trained_config_path).open("w") as f:
        json.dump(trained_config, f, indent=4)
