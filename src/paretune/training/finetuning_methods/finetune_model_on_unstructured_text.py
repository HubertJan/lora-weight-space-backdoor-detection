import torch
from benchmark.evaluation.energy_evaluation import extrapolate_training_flops
from benchmark.profiler import NvidiaProfiler
from datasets import DatasetDict
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig, PreTrainedModel
from trl import SFTConfig, SFTTrainer

from paretune.core.base_models.base_models import BaseModelType
from paretune.core.base_models.llama3 import setup_base_model, setup_tokenizer
from paretune.core.profiler.profiler import NvidiaProfiler
from paretune.training.enums import FinetuningMethod


def finetune_model_on_unstructured_text(  # noqa: PLR0913
    dataset: DatasetDict,
    base_model_type: BaseModelType,
    cache_directory: str,
    target_modules: list[str],
    rank: int,
    batch_size: int,
    finetuning_method: FinetuningMethod = FinetuningMethod.FULL_FINETUNING,
    profiler: NvidiaProfiler | None = None,
    *,  # Ensure all following arguments are keyword-only
    use_quantization: bool = False,
) -> tuple[PreTrainedModel, float]:
    assert base_model_type == BaseModelType.LLAMA3  # noqa: S101
    quantization_config = (
        BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        if use_quantization
        else None
    )

    model = setup_base_model(quantization_config)

    if use_quantization:
        model = prepare_model_for_kbit_training(model)

    tokenizer = setup_tokenizer()

    if finetuning_method == FinetuningMethod.LORA:
        peft_config = LoraConfig(
            lora_alpha=64,
            lora_dropout=0.05,
            r=rank,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
        )

        model.add_adapter(peft_config)

    trainer_args = SFTConfig(
        output_dir=cache_directory,
        optim="paged_adamw_8bit",
        gradient_accumulation_steps=2,
        log_level="debug",
        save_steps=1000,
        logging_steps=50,
        learning_rate=2e-5,
        warmup_steps=30,
        lr_scheduler_type="linear",
        dataset_batch_size=batch_size,
        max_seq_length=tokenizer.model_max_length,
    )

    trainer = SFTTrainer(
        model,
        train_dataset=dataset,
        args=trainer_args,
        processing_class=tokenizer,
    )

    # TODO: Note that the number of tokens per sequence is hardcoded to 265
    # for now. We should probably calculate this from the dataset
    # and the tokenizer.
    total_flops = extrapolate_training_flops(
        model,
        tokenizer,
        num_training_samples=len(dataset),
        num_tokens_per_sequence=265,
        batch_size=batch_size,
        num_epochs=trainer_args.num_train_epochs,
        num_gradient_accumulation_steps=trainer_args.gradient_accumulation_steps,
    )

    if profiler:
        profiler.record_step("finetuning_start")

    trainer.train()

    if profiler:
        profiler.record_step("finetuning_end")

    return model, total_flops
