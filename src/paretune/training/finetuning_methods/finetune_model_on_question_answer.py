import torch
from benchmark.evaluation.energy_evaluation import extrapolate_training_flops
from benchmark.profiler import NvidiaProfiler
from datasets import DatasetDict
from peft import LoraConfig
from transformers import PreTrainedModel, PreTrainedTokenizer
from trl import SFTConfig, SFTTrainer

from paretune.core.base_models import llama3_question_answer_chat_template
from paretune.core.base_models.base_models import BaseModelType
from paretune.training.enums import FinetuningMethod


def finetune_model_on_question_answer(  # noqa: PLR0913
    dataset: DatasetDict,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    base_model_type: BaseModelType,
    cache_directory: str,
    target_modules: list[str],
    rank: int,
    batch_size: int,
    finetuning_method: FinetuningMethod = FinetuningMethod.FULL_FINETUNING,
    profiler: NvidiaProfiler | None = None,
    *,  # Ensure all following arguments are keyword-only
    epochs: int = 3,
    completion_only_loss: bool = True,
    new_adapter: bool = False,
) -> tuple[PreTrainedModel, float]:
    assert base_model_type == BaseModelType.LLAMA3  # noqa: S101
    templated_train_dataset = dataset.map(
        lambda data: llama3_question_answer_chat_template.generate_training_dict(
            # TODO: We should probably check first if those columns exist to
            # have better error handling
            data["question"],
            data["answer"],
        ),
    )

    collator = llama3_question_answer_chat_template.setup_collator(
        tokenizer,
    )

    if finetuning_method == FinetuningMethod.LORA and new_adapter:
        peft_config = LoraConfig(
            lora_alpha=16,
            lora_dropout=0.05,
            r=rank,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=target_modules,
            use_rslora=True,
        )
        model.add_adapter(peft_config)

    trainer_args = SFTConfig(
        output_dir=cache_directory,
        optim="paged_adamw_8bit",
        gradient_accumulation_steps=1,
        log_level="debug",
        save_steps=100,
        logging_steps=50,
        learning_rate=2e-5,
        warmup_steps=30,
        lr_scheduler_type="linear",
        dataset_batch_size=batch_size,
        max_seq_length=tokenizer.model_max_length,
        num_train_epochs=epochs,
        completion_only_loss=completion_only_loss,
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
    # Note this calculation doesn't work on multi GPU, so set None then
    if torch.cuda.device_count() <= 1:
        total_flops = extrapolate_training_flops(
            model,
            tokenizer,
            num_training_samples=len(templated_train_dataset),
            num_tokens_per_sequence=265,
            batch_size=batch_size,
            num_epochs=trainer_args.num_train_epochs,
            num_gradient_accumulation_steps=trainer_args.gradient_accumulation_steps,
        )
    else:
        total_flops = None

    if profiler:
        profiler.record_step("finetuning_start")

    trainer.train()

    if profiler:
        profiler.record_step("finetuning_end")

    return model, total_flops
