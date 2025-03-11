import argparse
import os
import json
from datetime import datetime

from lora_bp.profiler import NvidiaProfiler
from paretune.merging.domain_logic import MergingMethods, peft_merge
from paretune.shared.preparation import get_model_specific_helper, BaseModelTypes
from paretune.shared.cli_helpers import (
    validate_name,
    get_adapter_list,
    append_merge_config_to_name,
    clear_merging_dir
)
from paretune.shared.cluster_utils import (
    load_shared_model_directory,
    migrate_huggingface_cache_directory_to_shared_disk
)
from paretune.shared.logging import logger

def run_cli():
    parser = _setup_parser()
    args = parser.parse_args()
    logger.info(f"Starting with arguments: {args}")

    validate_name(args.name)

    model_helper = get_model_specific_helper(args.base_model)
    adapters = get_adapter_list(args.adapters)
    weights = args.weights
    if weights is None or len(weights) != len(adapters):
        logger.warning("Weights not provided or not matching the number of adapters, using equal weights.")
        weights = [1 / len(adapters)] * len(adapters)

    name = append_merge_config_to_name(args.name, args.base_model, args.merge_type, adapters, weights)
    migrate_huggingface_cache_directory_to_shared_disk()
    model_dir = os.path.join(load_shared_model_directory(), name)

    if os.path.exists(model_dir):
        new_model_dir = os.path.join(load_shared_model_directory(), f"{name}_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}")
        logger.warning(f"Model directory already exists: {model_dir}, saving to {new_model_dir}")
        model_dir = new_model_dir

    profiling_file_path = os.path.join(model_dir, 'profiler.csv')

    logger.info(f"Setup Nvidia profiler cache file at \"{profiling_file_path}\"")
    with NvidiaProfiler(
        interval=1000,
        cache_file=profiling_file_path,
        force_cache=True
    ) as profiler:
        logger.info("Starting adapter merging...")
        model = peft_merge(
            model_helper=model_helper,
            adapters=adapters,
            merging_method=args.merge_type,
            weights=weights,
            density=args.density,
            name=name,
            profiler=profiler
        )
    logger.info(f"Model finetuning completed, saving to: {model_dir}")
    model.save_pretrained(save_directory=model_dir)
    clear_merging_dir(model_dir, name)

    trained_config = {
        "method": "merging",
        "merging_method": args.merge_type,
        "name": name,
        "base_model": args.base_model,
        "adapters": args.adapters,
        "weights": weights,
        "density": args.density,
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
        required=True,
        help="The pre-trained model to use for finetuning."
    )

    parser.add_argument(
        "--name",
        type=str,
        required=True,
        help="The name of the result directory, has to be {ticket_id}_{yyyy-mm-dd}_{optionally: name}."
    )

    parser.add_argument(
        "--merge_type",
        type=str,
        required=True,
        choices=[method.value for method in MergingMethods],
        help="The merge type to use when merging adapters."
    )

    parser.add_argument(
        "--adapters",
        type=str,
        required=True,
        choices=list(os.listdir(load_shared_model_directory())),
        nargs="+",
        help="The adapters to merge."
    )

    parser.add_argument(
        "--weights",
        type=float,
        default=None,
        nargs="+",
        help="The weights to use for merging the adapters. Default is equal weights."
    )

    parser.add_argument(
        "--density",
        type=float,
        default=0.0,
        help="The density for peft merging."
    )

    return parser

if __name__ == "__main__":
    run_cli()

