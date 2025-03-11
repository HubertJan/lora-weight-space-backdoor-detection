import argparse
import os
import json
from datetime import datetime

from lora_bp.profiler import NvidiaProfiler
from paretune.training.domain_logic import FinetuningMethod, finetune_model
from paretune.shared.preparation import (
    load_dataset_dict,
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
    name = append_train_config_to_name(
        args.name,
        args.base_model,
        args.dataset,
        args.sample_sizes,
        args.lora,
        args.quantize
    )
    migrate_huggingface_cache_directory_to_shared_disk()
    model_dir = os.path.join(load_shared_model_directory(), name)

    if os.path.exists(model_dir):
        new_model_dir = os.path.join(load_shared_model_directory(), f"{name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
        logger.warning(f"Model directory already exists: {model_dir}, saving to {new_model_dir}")
        model_dir = new_model_dir

    profiling_file_path = os.path.join(model_dir, 'profiler.csv')
    cache_directory_path = os.path.join(model_dir, "training_temp")

    dataset = load_dataset_dict(
        dataset=args.dataset,
        sample_sizes=args.sample_sizes,
        seed=args.seed
    )

    model_helper = get_model_specific_helper(args.base_model)

    logger.info(f"Setup Nvidia profiler cache file at \"{profiling_file_path}\"")
    with NvidiaProfiler(
        interval=1000,
        cache_file=profiling_file_path,
        force_cache=True
    ) as profiler:
        logger.info("Starting model finetuning...")
        model = finetune_model(
            dataset=dataset,
            model_helper=model_helper,
            cache_directory=cache_directory_path,
            finetuning_method=FinetuningMethod.LORA if args.lora else FinetuningMethod.FULL_FINETUNING,
            target_modules=args.target_modules,
            rank=args.rank,
            batch_size=args.batch_size,
            quantize=args.quantize,
            profiler=profiler
        )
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
        help="The pre-trained model to use for finetuning."
    )

    parser.add_argument(
        "--name",
        type=str,
        help="The name of the result directory, has to be {ticket_id}_{yyyy-mm-dd}_{optionally: name}."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        choices=list(os.listdir(load_shared_datasets_directory())),
        help="The dataset categories to use for finetuning (space-separated list)."
    )

    parser.add_argument(
        "--lora",
        action="store_true",
        help="Enable LoRA finetuning."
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
        default=["k_proj", "q_proj", "gate_proj", "up_proj", "o_proj", "v_proj", "down_proj"],
        help="Target modules for LoRA finetuning."
    )
    return parser

if __name__ == "__main__":
    run_cli()
