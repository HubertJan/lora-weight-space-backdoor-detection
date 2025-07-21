import csv
import json
import os

import plotly.express as px

from paretune.storage.paths import get_trained_models_shared_directory


def _get_energy_metrics(ticket_id, base_model):
    """Gather energy metrics and associated scores for a given ticket_id/base_model."""

    def _extract_label(config):
        """Helper to determine the label string from a training/merging config."""
        method = config.get("method")
        if method == "training":
            lora_val = config.get("lora", False)
            quantize_val = config.get("quantize", False)
            if lora_val:
                return "qlora" if quantize_val else "lora"
            return "qfull_ft" if quantize_val else "full_ft"
        if method == "merging":
            return config.get("merging_method", "merging")
        return None

    models_dir = get_trained_models_shared_directory()
    metrics = []

    for dirname in filter(
        lambda d: str(d).startswith(f"{ticket_id}_"),
        models_dir.iterdir(),
    ):
        dir_path = models_dir / dirname  # os.path.join(models_dir, dirname)
        config_path = dir_path / "trained_config.json"

        if not dir_path.is_dir() or not config_path.exists():
            continue

        try:
            with config_path.open() as f:
                config = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue

        if config.get("base_model") != base_model:
            continue

        label = _extract_label(config)
        if not label:
            continue

        metrics.append(
            {
                "name": config.get("name"),
                "label": label,
                "energy": config.get("energy"),
                "logloss": config.get("logloss"),
                "bertscore_precision": config.get("bertscore_precision"),
                "bertscore_f1": config.get("bertscore_f1"),
                "bertscore_recall": config.get("bertscore_recall"),
                "llmjudge": config.get("llmjudge"),
            }
        )

    return metrics


def generate_pareto_scatter(ticket_id: str, base_model: str) -> None:
    metrics = _get_energy_metrics(ticket_id, base_model)

    for metric_key in [
        "logloss",
        "bertscore_recall",
        "bertscore_precision",
        "bertscore_f1",
        "llmjudge",
    ]:
        points = [
            {
                "energy": m["energy"],
                metric_key: m[metric_key],
                "label": m["label"],
                "adapter": m["name"],
            }
            for m in metrics
            if m.get("energy") is not None and m.get(metric_key) is not None
        ]
        if not points:
            continue

        fig = px.scatter(
            points,
            x="energy",
            y=metric_key,
            text="label",
            labels={"energy": "Energy", metric_key: metric_key.capitalize()},
            title=f"Energy vs {metric_key.capitalize()}",
        )
        fig.update_traces(textposition="top center")
        fig.write_image(
            os.path.join(
                os.path.dirname(__file__),
                "../../results",
                f"pareto_front_{metric_key}_{base_model}_{ticket_id}.svg",
            ),
        )

    output_csv_file = os.path.join(
        os.path.dirname(__file__),
        "results",
        f"pareto_front_{base_model}_{ticket_id}.csv",
    )
    with open(output_csv_file, "w", newline="") as csvfile:
        fieldnames = [
            "name",
            "label",
            "energy",
            "logloss",
            "bertscore_precision",
            "bertscore_f1",
            "bertscore_recall",
            "llmjudge",
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)
