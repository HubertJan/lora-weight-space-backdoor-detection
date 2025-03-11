import pandas as pd
import os
import json
from paretune.shared.logging import logger

def calculate_energy_metric(path):
    config_path = os.path.join(path, "trained_config.json")
    csv_path = os.path.join(path, "profiler.csv")

    if not os.path.exists(config_path):
        print(f"No trained_config.json found in {path}.")
        return

    with open(config_path, "r") as f:
        config = json.load(f)

    method = config.get("method")
    if not method:
        print("The configuration does not specify a 'method'.")
        return

    if method == "training":
        step = "finetuning_start"
    elif method == "merging":
        step = "merging_start"
    else:
        print(f"Method '{method}' is not recognized.")
        return

    if not os.path.exists(csv_path):
        print(f"No profiler.csv found in {path}.")
        return

    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="mixed", errors="coerce")
    df = df.dropna(subset=["timestamp"])
    step_df = df[df["record_step"] == step]

    if not step_df.empty:

        avg_power = step_df["power"].mean()
        time_diff = (step_df["timestamp"].max() - step_df["timestamp"].min()).total_seconds()

        result = avg_power * time_diff
        return result
    else:
        print(f"No records found for step '{step}' in {csv_path}.")
        return

def evaluate_energy(trained, trained_config):
    logger.info(f"Running energy evaluation with model: {trained.name}")
    result = calculate_energy_metric(trained.model_id)
    logger.info(f"Energy consumption: {result}")
    trained_config['energy'] = result
    return trained_config
