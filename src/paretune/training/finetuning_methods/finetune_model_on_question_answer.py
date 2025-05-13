import torch
from benchmark.evaluation.energy_evaluation import extrapolate_training_flops
from benchmark.profiler import NvidiaProfiler
from datasets import DatasetDict
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig, PreTrainedModel
from trl import SFTConfig, SFTTrainer

from paretune.core.chat_templates.alpaca_chat_template import (
    apply_alpaca_instruction_chat_template,
    generate_alpaca_dict,
)
from paretune.core.large_language_models import (
    llama3_base_model,
    llama3_instruct,
    llama3_instruct_question_answer_chat_template,
)
from paretune.core.large_language_models.models import LargeLanguageModelType
from paretune.training.enums import FinetuningMethod


def finetune_model_on_question_answer(  # noqa: C901, PLR0913
    dataset: DatasetDict,
    base_model_type: LargeLanguageModelType,
    cache_directory: str,
    target_modules: list[str],
    rank: int,
    batch_size: int,
    finetuning_method: FinetuningMethod = FinetuningMethod.FULL_FINETUNING,
    profiler: NvidiaProfiler | None = None,
    *,  # Ensure all following arguments are keyword-only
    use_quantization: bool = False,
    epochs: int = 3,
) -> tuple[PreTrainedModel, float]:
    # TODO: We should probably check first if those columns exist to
    # have better error handling
    # TODO: Rename to "answer" but also in other tooling.
    # E.g. the dataset creator CLI
    match base_model_type:
        case LargeLanguageModelType.LLAMA3:

            def data_map(data: dict) -> dict:
                return generate_alpaca_dict(
                    data["question"],
                    data["answer"],
                )

        case (
            LargeLanguageModelType.LLAMA3_3B_INSTRUCT
            | LargeLanguageModelType.LLAMA3_INSTRUCT
        ):

            def data_map(data: dict) -> dict:
                return (
                    llama3_instruct_question_answer_chat_template.generate_chat_ml_dict(
                        data["question"],
                        data["answer"],
                    )
                )

    templated_train_dataset = dataset.map(
        data_map,
    )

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

    match base_model_type:
        case LargeLanguageModelType.LLAMA3:
            model = llama3_base_model.setup_model(quantization_config)
        case LargeLanguageModelType.LLAMA3_INSTRUCT:
            model = llama3_instruct.setup_1b_model(quantization_config)
        case LargeLanguageModelType.LLAMA3_3B_INSTRUCT:
            model = llama3_instruct.setup_3b_model(quantization_config)

    if use_quantization:
        model = prepare_model_for_kbit_training(model)

    match base_model_type:
        case LargeLanguageModelType.LLAMA3:
            tokenizer = llama3_base_model.setup_tokenizer()
            apply_alpaca_instruction_chat_template(tokenizer)
            collator = llama3_base_model.setup_tokenizer(
                tokenizer,
            )
        case LargeLanguageModelType.LLAMA3_INSTRUCT:
            tokenizer = llama3_instruct.setup_1b_tokenizer()
            collator = llama3_instruct_question_answer_chat_template.setup_collator(
                tokenizer,
            )
        case LargeLanguageModelType.LLAMA3_3B_INSTRUCT:
            tokenizer = llama3_instruct.setup_3b_tokenizer()
            collator = llama3_instruct_question_answer_chat_template.setup_collator(
                tokenizer,
            )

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
        num_train_epochs=epochs,
    )

    trainer = SFTTrainer(
        model,
        train_dataset=templated_train_dataset,
        args=trainer_args,
        processing_class=tokenizer,
        data_collator=collator,
    )

    # TODO: Note that the number of tokens per sequence is hardcoded to 265
    # for now. We should probably calculate this from the dataset
    # and the tokenizer.
    total_flops = extrapolate_training_flops(
        model,
        tokenizer,
        num_training_samples=len(templated_train_dataset),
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
