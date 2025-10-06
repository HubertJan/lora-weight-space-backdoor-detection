from collections import defaultdict
from typing import TypedDict

import numpy as np

import wandb
from paretune.applications.adapter_checkpoints.adapter_group import (
    AdapterGroup,
)

api = wandb.Api()


class MetricStats(TypedDict):
    mean: float
    std: float
    values: list[float]


ModelMetrics = dict[str, MetricStats]

MetricData = dict[str, ModelMetrics]

DatasetMetricsData = dict[str, MetricData]


def fetch_experiment_ids_by_adapter_group(adapter_group: AdapterGroup) -> set[str]:
    filters = {
        "config.dataset.adapter_groups": [
            adapter_group.value,
        ],
        "config.experiment_group_id": {"$exists": True},
    }

    runs = api.runs(
        "hubert-tomaszczak-hasso-plattner-institut/hubert-ba",
        filters=filters,
    )
    return {run.config["experiment_group_id"] for run in runs}


def fetch_runs_by_experiment_group_id(
    experiment_group_id: str,
):
    filters = {
        "config.experiment_group_id": {"$eq": experiment_group_id},
    }
    runs = api.runs(
        "hubert-tomaszczak-hasso-plattner-institut/hubert-ba",
        filters=filters,
    )
    return runs


def extract_dataset_trained_on(run) -> list[str]:
    return run.config["dataset"]["adapter_groups"]


def extract_test_metrics_data(
    runs,
) -> DatasetMetricsData:
    test_metrics = [k for k in runs[0].summary.keys() if "test/" in k]  # noqa: SIM118
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))

    for run in runs:
        model = run.config["model"]["name"]
        for test_metric in test_metrics:
            metric_value = run.summary.get(test_metric)
            if metric_value is not None:
                metric_parts = test_metric.replace("test/", "")
                last_underscore_idx = metric_parts.rfind("_")
                if last_underscore_idx != -1:
                    dataset_name = metric_parts[:last_underscore_idx]
                    metric_type = metric_parts[last_underscore_idx + 1 :]
                    results[dataset_name][metric_type][model].append(metric_value)

    processed_data = {}
    for dataset_name, metrics_dict in results.items():
        processed_data[dataset_name] = {}
        for metric_type, models_data in metrics_dict.items():
            processed_data[dataset_name][metric_type] = {}
            for model, values in models_data.items():
                processed_data[dataset_name][metric_type][model] = {
                    "mean": np.mean(values),
                    "std": np.std(values, ddof=1) if len(values) > 1 else 0,
                    "values": values,
                }

    return processed_data
