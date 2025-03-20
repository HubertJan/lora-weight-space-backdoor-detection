import argparse
import sys
import os
from paretune.evaluation.accuracy.domain_logic import AccuracyMetric
from paretune.shared.preparation import (
    BaseModelTypes,
    get_model_specific_helper
)
from paretune.shared.cluster_utils import (
    load_shared_model_directory,
    load_shared_datasets_directory
)
from paretune.shared.logging import logger
from paretune.shared.cli_helpers import load_model_and_tokenizer
from paretune.evaluation.interactive import interactive_evaluation
from paretune.evaluation.metric_evaluation_helper import metric_evaluation

def run_cli():
    parser = _setup_parser()
    args = parser.parse_args()

    model_helper = get_model_specific_helper(args.base_model)
    logger.info(f"Running evaluation in mode: {args.modes}")
    if "interactive" in args.modes or "i" in args.modes:
        model, tokenizer = load_model_and_tokenizer(model_helper)
        if len(args.modes) > 1:
            sys.exit("Error: Interactive mode does not support additional modes.")
        logger.info("Running interactive mode.")
        interactive_evaluation(model, tokenizer, model_helper)
    else:
        if not args.base_model:
            sys.exit("Error: --base_model.")
        metric_evaluation(args, model_helper)

def _setup_parser():
    parser = argparse.ArgumentParser(description="Run interactive mode or full evaluation.")

    parser.add_argument(
        "--modes",
        choices=["inference", "i", "accuracy", "a", "energy", "e", "visualize", "v"],
        required=True,
        nargs="+",
        help="Choose interence (i) or arbitrary combination of accuracy (a), energy (e) and visualize (v)."
    )

    parser.add_argument(
        "--dataset",
        type=str,
        help="Dataset name (required for full evaluation).",
        choices=list(os.listdir(load_shared_datasets_directory()))
    )

    parser.add_argument(
        "--base_model",
        type=str,
        required=True,
        help="Base model name.",
        choices=[model.value for model in BaseModelTypes]
    )

    parser.add_argument(
        "--trained_model_id",
        type=str,
        help="Finetuned model or trained name.",
        choices=list(os.listdir(load_shared_model_directory()))
    )

    parser.add_argument(
        "--sample_size",
        type=int,
        default=(100, 100, 100),
        nargs=3,
        help="Sample size for evaluation (required for full evaluation), Default: 100 100 100."
    )

    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for evaluation. Default: 32."
    )

    parser.add_argument(
        "--accuracy_metrics",
        type=str,
        help="Metrics for accuracy evaluation.",
        nargs="+",
        choices=[metric.value for metric in AccuracyMetric],
    )

    parser.add_argument(
        "--seed",
        type=int,
        help="Random seed."
    )

    parser.add_argument(
        "--trained_ticket_id",
        type=int,
        help="Ticket ID for the adapters to visualize in energy vs accuracy plot or calculate the energy or accuracy metrics for."
    )

    return parser

if __name__ == "__main__":
    run_cli()
