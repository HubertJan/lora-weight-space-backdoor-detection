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

class DatasetFormat(StrEnum):
    UNSTRUCTURED_TEXT = "unstructured_text"
    QUESTION_ANSWER = "question_answer"


# Note: Both "finetune_model_on_unstructured_text" and 
# "finetune_model_on_question_answer" are pretty similar rn but I dont want to
# introduce some abstraction that might be broken after introducing one more 
# finetuning method.
# So let's wait with that but DO something before stuff starts to get ugly.

def finetune_model_on_unstructured_text(
    dataset: DatasetDict,
    model_helper: ModelSpecificHelper,
    cache_directory: str,
    target_modules: list[str],
    rank: int,
    batch_size: int,
    finetuning_method: FinetuningMethod = FinetuningMethod.FULL_FINETUNING,
    use_quantization: bool = False,
    profiler: NvidiaProfiler | None = None,
) -> PreTrainedModel:
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16
    ) if use_quantization else None
    
    model = model_helper.setup_base_model(
        quantization_config
    )
    
    if use_quantization:
        model = prepare_model_for_kbit_training(model)
    
    tokenizer = model_helper.setup_tokenizer()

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
        train_dataset=dataset,
        args=trainer_args,
        processing_class=tokenizer,
    )
    
    if profiler: 
        profiler.record_step("finetuning_start")

    trainer.train()

    if profiler: 
        profiler.record_step("finetuning_end")
    
    return model


def finetune_model_on_question_answer(
    dataset: DatasetDict,
    model_helper: ModelSpecificHelper,
    cache_directory: str,
    target_modules: list[str],
    rank: int,
    batch_size: int,
    finetuning_method: FinetuningMethod = FinetuningMethod.FULL_FINETUNING,
    use_quantization: bool = False,
    profiler: NvidiaProfiler | None = None,
) -> PreTrainedModel:
    templated_train_dataset = dataset.map(
        lambda data:model_helper.generate_training_chat_template_dict(
            # TODO: We should probably check first if those columns exist to 
            # have better error handling
            
            data["question"],
            
            # TODO: Rename to "answer" but also in other tooling. E.g. the dataset creator CLI
            data["response"], 
        )
    )

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16
    ) if use_quantization else None
    
    model = model_helper.setup_base_model(
        quantization_config
    )
    
    if use_quantization:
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
    
    if profiler: 
        profiler.record_step("finetuning_start")

    trainer.train()

    if profiler: 
        profiler.record_step("finetuning_end")
    
    return model

def is_splitted_dataset(dataset: any):
    return isinstance(dataset, dict) 

def has_split_named(dataset: dict, split_name: str):
    return is_splitted_dataset(dataset) and split_name in dataset.keys()