from __future__ import annotations

import json
from typing import Annotated

import typer
from benchmark.profiler import NvidiaProfiler
from dotenv import load_dotenv

# Ignore warning as used by Typer
from paretune.core.large_language_models.models import (
    LargeLanguageModelType,  # noqa: TC001
)
from paretune.core.logging import setup_logger
from paretune.merging.domain_logic import MergeMethod, peft_merge
from paretune.storage.cli_helpers import clear_merging_dir
from paretune.storage.naming import build_merging_trained_resource_key
from paretune.storage.trained_resource import TrainedResource, TrainedResourceType

_LOGGER = setup_logger(__name__)

app = typer.Typer()

load_dotenv()


def _trained_resource_keys_callback(
    ctx: typer.Context,
    trained_resource_keys: list[str],
) -> list[str]:
    if ctx.resilient_parsing:
        return None

    resources = [
        TrainedResource.load_trained_resource(trained_resource_key)
        for trained_resource_key in trained_resource_keys
    ]
    for i, r in enumerate(resources):
        if r.resource_type != TrainedResourceType.ADAPTER:
            resources[i] = None

    if None in resources:
        _LOGGER.error(
            (
                "At least one adapter is invalid: it either does not exist or "
                "is not an adapter. Valid adapters: %s"
            ),
            [resource.key for resource in resources],
        )
        raise typer.Exit

    return trained_resource_keys


@app.command()
def merge(
    base_model: Annotated[
        LargeLanguageModelType,
        typer.Argument(help="The pre-trained model to use for finetuning."),
    ],
    merge_method: Annotated[
        MergeMethod,
        typer.Argument(help="The merge type to use when merging adapters."),
    ],
    adapter_trained_resource_keys: Annotated[
        list[str],
        typer.Argument(
            metavar="ADAPTER-KEYS",
            help="The adapters to merge.",
            callback=_trained_resource_keys_callback,
        ),
    ],
    weights: Annotated[
        list[float] | None,
        typer.Option(
            help=(
                "The weights to use for merging the adapters. Default is equal weights."
            ),
        ),
    ] = None,
    density: Annotated[
        float,
        typer.Option(
            help="The density for peft merging, which is the ratio of how many adapter weights to keep.",
        ),
    ] = 1.0,
) -> None:
    adapter_trained_resources = [
        TrainedResource.load_trained_resource(trained_resource_key)
        for trained_resource_key in adapter_trained_resource_keys
    ]

    weights = _validate_weights(weights, adapter_trained_resources, merge_method)

    merging_trained_resource_key = build_merging_trained_resource_key(
        base_model,
        merge_method,
        weights,
        adapter_trained_resource_keys,
        weights,
    )
    merge_adapter_resource = TrainedResource.setup_directory(
        merging_trained_resource_key,
    )

    _LOGGER.info(
        'Setup Nvidia profiler cache file at "%s"',
        merge_adapter_resource,
    )
    with NvidiaProfiler(
        interval=1000,
        cache_file=merge_adapter_resource.profiler_path,
        force_cache=True,
    ) as profiler:
        _LOGGER.info("Starting adapter merging...")
        model = peft_merge(
            adapters=adapter_trained_resources,
            merging_method=merge_method,
            weights=weights,
            density=density,
            name=merging_trained_resource_key,
            profiler=profiler,
        )
    _LOGGER.info(
        "Model finetuning completed, saving to: %s",
        merge_adapter_resource.path,
    )

    model.save_pretrained(save_directory=merge_adapter_resource.path)
    clear_merging_dir(merge_adapter_resource.path, merging_trained_resource_key)

    trained_config = {
        "method": "merging",
        "merging_method": merge_method,
        "name": merging_trained_resource_key,
        "base_model": base_model,
        "adapters": adapter_trained_resource_keys,
        "weights": weights,
        "density": density,
    }
    with merge_adapter_resource.trained_config_path.open(
        "w",
    ) as f:
        json.dump(trained_config, f, indent=4)


def _validate_weights(
    weights: list[float],
    adapter_trained_resources: list[TrainedResource],
    _merge_method: MergeMethod,
) -> list[float]:
    if weights is not None and len(weights) == len(adapter_trained_resources):
        return weights
    _LOGGER.warning(
        "Weights not provided or not matching the number of adapters, "
        "using equal weights.",
    )
    return [1 / len(adapter_trained_resources)] * len(adapter_trained_resources)
