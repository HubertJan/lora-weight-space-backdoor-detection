from pathlib import Path

from workflows.sandbox.wandb_diagrams.latex import (
    MethodDict,
    MetricDict,
    create_latex_table,
)
from workflows.sandbox.wandb_diagrams.wandb_fetch import (
    DatasetMetricsData,
    extract_test_metrics_data,
    fetch_runs_by_experiment_group_id,
)


def aggregate_metrics(
    data: DatasetMetricsData,
) -> tuple[list[MethodDict], list[MetricDict]]:
    methods: dict[str, MethodDict] = {}
    metrics: dict[str, MetricDict] = {}

    for dataset_name, metric_types in data.items():
        for metric_type, model_metrics in metric_types.items():
            # Create metric entry if not exists
            metric_key = f"{dataset_name}_{metric_type}"
            if metric_key not in metrics:
                metrics[metric_key] = {
                    "id": metric_key,
                    "header": f"{dataset_name} {metric_type}",
                    "format": "decimal",
                    "precision": 2,
                    "dataset": dataset_name,
                }

            # Process each model
            for model_name, stats in model_metrics.items():
                # Create method entry if not exists
                if model_name not in methods:
                    methods[model_name] = {
                        "name": model_name,
                        "metrics": {},
                    }

                # Add metric stats to method
                methods[model_name]["metrics"][metric_key] = {
                    "value": stats["mean"],
                    "std": stats["std"],
                }

    return list(methods.values()), list(metrics.values())


def create_latex_table_for_comparison(
    experiment_group_id: str,
    latex_file_path: Path,
) -> None:
    runs = fetch_runs_by_experiment_group_id(experiment_group_id)
    data = extract_test_metrics_data(runs)
    metrics = aggregate_metrics(data)
    latex = create_latex_table(*metrics, "Comparison")

    output_file = latex_file_path / f"{experiment_group_id}.tex"
    if output_file.exists():
        print(f"Replacing existing file: {output_file}")

    with output_file.open("w") as f:
        f.write(latex)
