from enum import StrEnum
from transformers import BitsAndBytesConfig, PreTrainedModel
from datasets import DatasetDict
from peft import LoraConfig, prepare_model_for_kbit_training
import torch as torch
from trl import SFTTrainer, SFTConfig

from lora_bp.profiler import NvidiaProfiler
from paretune.shared.model_specific_helpers import ModelSpecificHelper

class FinetuningMethod(StrEnum):
    LORA = "lora"
    FULL_FINETUNING = "full_finetuning"

def finetune_model(
    dataset: DatasetDict,
    model_helper: ModelSpecificHelper,
    cache_directory: str,
    target_modules: list[str],
    rank: int,
    batch_size: int,
    finetuning_method: FinetuningMethod = FinetuningMethod.FULL_FINETUNING,
    quantize: bool = False,
    profiler: NvidiaProfiler = None,
) -> PreTrainedModel:
    train_dataset = dataset["train"]
    templated_train_dataset = train_dataset.map(
        lambda data: model_helper.generate_training_chat_template_dict(
            data["question"],
            data["response"],
        )
    )

    quantization_config = None
    if quantize:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16
        )

    model = model_helper.setup_base_model(
        quantization_config
    )
    if quantize:
        model = prepare_model_for_kbit_training(model)

    tokenizer = model_helper.setup_tokenizer()
    collator = model_helper.setup_chat_template_collator(tokenizer)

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
        max_seq_length=tokenizer.model_max_length
    )

    trainer = SFTTrainer(
        model,
        train_dataset=templated_train_dataset,
        args=trainer_args,
        processing_class=tokenizer,
        data_collator=collator,
    )

    if profiler: profiler.record_step("finetuning_start")

    trainer.train()

    if profiler: profiler.record_step("finetuning_end")

    return model
