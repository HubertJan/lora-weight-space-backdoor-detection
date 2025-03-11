import os
import sys
import json
from paretune.evaluation.accuracy import evaluate_accuracy
from paretune.evaluation.energy.domain_logic import evaluate_energy
from paretune.shared.preparation import (
    load_trained_weights,
    load_dataset_dict
)
from paretune.shared.cluster_utils import load_shared_model_directory
from paretune.shared.logging import logger
from paretune.evaluation.pareto_front.visualize import visualize
from paretune.shared.cli_helpers import (
    get_trained_resource,
    get_trained_resources_list,
    get_config_from_trained_resource,
    load_model_and_tokenizer,
    get_config_from_trained_resource
)

def metric_evaluation(args, model_helper):
    if any(['energy' in args.modes, 'e' in args.modes, 'accuracy' in args.modes, 'a' in args.modes]):
        _calculate_metrics(args, model_helper)
    if "visualize" in args.modes or "v" in args.modes:
        _visalize(args)

def _calculate_metrics(args, model_helper):
    evaluation_models = []
    if args.trained_model_id:
        trained = get_trained_resource(args.trained_model_id)
        evaluation_models.append(trained)
    elif args.trained_ticket_id:
        evaluation_models = _get_trained_resources_from_id(args.trained_ticket_id, args.base_model)

    for trained_resource in evaluation_models:
        model, tokenizer = load_model_and_tokenizer(model_helper)
        model = load_trained_weights(model, trained_resource)
        trained_config = get_config_from_trained_resource(trained_resource)
        if "energy" in args.modes or "e" in args.modes:
            if not (args.trained_model_id or args.trained_ticket_id):
                sys.exit("Error: --trained_model_id or --trained_ticket_id are required for energy evaluation.")
            trained_config = evaluate_energy(trained_resource, trained_config)

        if "accuracy" in args.modes or "a" in args.modes:
            if not (all([args.dataset, args.accuracy_metrics]) and (args.trained_model_id or args.trained_ticket_id)):
                sys.exit(
                    "Error: --dataset, --accuracy_metrics and (--trained_model or --trained_ticket_id) are required for accuracy evaluation."
                )
            logger.info(f"Running accuracy evaluation with dataset: {args.dataset}, base model: {args.base_model}, sample size: {args.sample_size}")
            dataset = load_dataset_dict(args.dataset, args.sample_size, args.seed)
            trained_config = evaluate_accuracy(model, tokenizer, dataset, model_helper, args.accuracy_metrics, args.batch_size, trained_config)
        with open(os.path.join(trained_resource.model_id, 'trained_config.json'), 'w') as f:
            json.dump(trained_config, f, indent=4)

def _visalize(args):
    if not args.trained_ticket_id:
        sys.exit("Error: --trained_ticket_id is required for visualization.")
    logger.info(f"Running visualization with adapter ticket ID: {args.trained_ticket_id}")
    visualize(args.trained_ticket_id, args.base_model)

def _get_trained_resources_from_id(id, base_model):
    models = []
    trained_resource_paths = os.listdir(load_shared_model_directory())
    trained_resources = get_trained_resources_list(trained_resource_paths)

    for trained in trained_resources:
        if os.path.basename(trained.model_id).startswith(f"{id}_"):
            trained_config = get_config_from_trained_resource(trained)
            if trained_config.get("base_model", None) == base_model:
                models.append(trained)
    return models
