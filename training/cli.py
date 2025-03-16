import argparse
import os
import json
from datetime import datetime

from datasets import load_from_disk

from lora_bp.profiler import NvidiaProfiler
from paretune.training.cli_helper import resolve_dataset_split, select_dataset_split
from paretune.training.domain_logic import DatasetFormat, FinetuningMethod, finetune_model_on_question_answer, finetune_model_on_unstructured_text
from paretune.shared.preparation import (
    get_model_specific_helper,
    BaseModelTypes,
)
from paretune.shared.cluster_utils import (
    load_shared_datasets_directory,
    load_shared_model_directory,
    migrate_huggingface_cache_directory_to_shared_disk
)
from paretune.shared.cli_helpers import (
    validate_name,
    append_train_config_to_name,
)
from paretune.shared.logging import logger

def run_cli():
    parser = _setup_parser()
    args = parser.parse_args()
    logger.info(f"Starting with arguments: {args}")

    validate_name(args.name)
    validate_name(args.dataset)
    
    model_file_name = append_train_config_to_name(
        args.name,
        args.base_model,
        args.dataset,
        args.sample_sizes,
        args.lora,
        args.quantize
    )
    migrate_huggingface_cache_directory_to_shared_disk()
    model_dir = os.path.join(load_shared_model_directory(), model_file_name)

    if os.path.exists(model_dir):
        new_model_dir = os.path.join(
            load_shared_model_directory(), 
            f"{model_file_name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
        )
        logger.warning(f"Model directory already exists: {model_dir}, saving to {new_model_dir}")
        model_dir = new_model_dir

    profiling_file_path = os.path.join(model_dir, 'profiler.csv')
    cache_directory_path = os.path.join(model_dir, "training_temp")

    complete_dataset = load_from_disk(
        os.path.join(
            load_shared_datasets_directory(), 
            args.dataset
        )
    )

    split = resolve_dataset_split(
        complete_dataset, 
        args.split,
    )
    dataset = select_dataset_split(
        complete_dataset, 
        split
    )
    
    dataset_format = DatasetFormat(args.format)
    finetuning_method = FinetuningMethod.LORA if args.lora else FinetuningMethod.FULL_FINETUNING
    use_quantization = args.quantize
    
    model_helper = get_model_specific_helper(args.base_model)


    logger.info(f"Setup Nvidia profiler cache file at \"{profiling_file_path}\"")
    with NvidiaProfiler(
        interval=1000,
        cache_file=profiling_file_path,
        force_cache=True
    ) as profiler:
        match dataset_format:
            case DatasetFormat.QUESTION_ANSWER:
                logger.info("Starting model finetuning...")
                model = finetune_model_on_question_answer(
                    dataset=dataset,
                    model_helper=model_helper,
                    cache_directory=cache_directory_path,
                    finetuning_method=finetuning_method,
                    target_modules=args.target_modules,
                    rank=args.rank,
                    batch_size=args.batch_size,
                    use_quantization=use_quantization,
                    profiler=profiler
                )
            case DatasetFormat.UNSTRUCTURED_TEXT:
                logger.info("Starting model finetuning...")
                model = finetune_model_on_unstructured_text(
                    dataset=dataset,
                    model_helper=model_helper,
                    cache_directory=cache_directory_path,
                    finetuning_method=finetuning_method,
                    target_modules=args.target_modules,
                    rank=args.rank,
                    batch_size=args.batch_size,
                    use_quantization=use_quantization,
                    profiler=profiler
                )
            case _:
                sys.exit(f"Error: Unsupported dataset format '{dataset_format}'. Supported formats are: {', '.join([f.value for f in DatasetFormat])}")
        
    logger.info(f"Model finetuning completed, saving to: {model_dir}")
    model.save_pretrained(save_directory=model_dir)

    trained_config = {
        "method": "training",
        "name": args.name,
        "base_model": args.base_model,
        "dataset": args.dataset,
        "lora": args.lora,
        "quantize": args.quantize,
        "sample_sizes": args.sample_sizes,
        "seed": args.seed,
        "split": split,
        "format": dataset_format,
    }
    with open(os.path.join(model_dir, "trained_config.json"), "w") as f:
        json.dump(trained_config, f, indent=4)


def _setup_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"Finetune a pretrained model on selected custom datasets."
    )

    parser.add_argument(
        "--base_model",
        type=str,
        choices=[model.value for model in BaseModelTypes],
        help="The pre-trained model to use for finetuning.",
        required=True,
    )

    parser.add_argument(
        "--name",
        type=str,
        help="The name of the result directory, has to be {ticket_id}_{yyyy-mm-dd}_{optionally: name}.",
        required=True,
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(os.listdir(load_shared_datasets_directory())),
        help="The dataset to use for finetuning (must be on cluster share folder).",
        required=True,
    )
    
    parser.add_argument(
        "--split",
        type=str,
        
        help=(
            "The dataset split to use for training. Options:\n"
            "- Specific split name (e.g., 'train', 'test')\n"
            "- 'all': Combines all available splits into one\n"
            "Default: Will try 'train' split first, falls back to 'all' if 'train' is not available."
        ),
    )
    
    parser.add_argument(
        "--format",
        type=str,
        choices=[format.value for format in DatasetFormat],
        default="question_answer",
        help="The format of the dataset and corresponding finetuning approach to use:\n" +
             "\n".join([format.value for format in DatasetFormat])
    )

    parser.add_argument(
        "--lora",
        action="store_true",
        help="Enable LoRA finetuning.",
    )

    parser.add_argument(
        "--quantize",
        action="store_true",
        help="Enable 4-bit quantization."
    )

    parser.add_argument(
        "--sample_sizes",
        type=int,
        default=(8000, 2000, 2000),
        nargs=3,
        help="""
            Number of samples to use for train test validation split, e.g. 80 10 10.
            Default: 8000 2000 2000.
            """
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="seed for shuffling dataset before selecting sample sizes"
    )

    parser.add_argument(
        "--rank",
        type=int,
        default=8,
        help="Rank for LoRA finetuning."
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for finetuning."
    )

    parser.add_argument(
        "--target_modules",
        type=str,
        nargs="+",
        # TODO: The model names are specific to a LLM model I believe.
        # We probably want to handle that
        default=["k_proj", "q_proj", "gate_proj", "up_proj", "o_proj", "v_proj", "down_proj"],
        help="Target modules for LoRA finetuning."
    )
    return parser
if __name__ == "__main__":
    run_cli()
