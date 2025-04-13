import json
import os

import pandas as pd

from paretune.shared.logging import setup_logger

_LOGGER = setup_logger(__name__)


def calculate_energy_metric(trained_model_id):
    config_path = os.path.join(trained_model_id, "trained_config.json")
    csv_path = os.path.join(trained_model_id, "profiler.csv")

    if not os.path.exists(config_path):
        _LOGGER.info(f"No trained_config.json found in {trained_model_id}.")
        return None

    with open(config_path) as f:
        config = json.load(f)

    method = config.get("method")
    if not method:
        _LOGGER.info("The configuration does not specify a 'method'.")
        return None

    if method == "training":
        step = "finetuning_start"
    elif method == "merging":
        step = "merging_start"
    else:
        _LOGGER.info(f"Method '{method}' is not recognized.")
        return None

    if not os.path.exists(csv_path):
        _LOGGER.info(f"No profiler.csv found in {trained_model_id}.")
        return None

    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce")
    df = df.dropna(subset=["timestamp"])
    step_df = df[df["record_step"] == step]

    if not step_df.empty:
        avg_power = step_df["power"].mean()
        time_diff = (
            step_df["timestamp"].max() - step_df["timestamp"].min()
        ).total_seconds()

        config["energy"] = float(avg_power * time_diff)

        with open(config_path, "w") as f:
            json.dump(config, f, indent=4)
        return None

    _LOGGER.info(f"No records found for step '{step}' in {csv_path}.")
    return None
