from collections import defaultdict

import matplotlib.pyplot as plt
import numpy as np

import wandb

api = wandb.Api()

runs = api.runs(
    "hubert-tomaszczak-hasso-plattner-institut/hubert-ba",
    filters={
        "config.experiment_group_id": {"$eq": "169952a1-71fa-42c6-99ac-e73c3dd0841e"},
    },
)

test_metrics = [k for k in runs[0].summary.keys() if "test/" in k]
dataset_trained_on = runs[0].config["dataset"]["adapter_groups"]


# Structure: results[metric][model] = list of values
results = defaultdict(lambda: defaultdict(list))

for run in runs:
    model = run.config["model"]["name"]
    for test_metric in test_metrics:
        metric_value = run.summary.get(test_metric)
        if metric_value is not None:
            results[test_metric][model].append(metric_value)

# Calculate averages and standard deviations for each metric and model
averages = defaultdict(dict)
std_devs = defaultdict(dict)
for metric, models_data in results.items():
    for model, values in models_data.items():
        averages[metric][model] = np.mean(values)
        std_devs[metric][model] = np.std(values, ddof=1) if len(values) > 1 else 0

# Create separate plots for each metric
for metric in test_metrics:
    if metric not in averages or not averages[metric]:
        continue

    models = list(averages[metric].keys())
    avg_values = [averages[metric][model] for model in models]
    std_values = [std_devs[metric][model] for model in models]

    plt.style.use(
        "/sc/home/hubert.tomaszczak/lora-bp/repo/paretune/src/workflows/sandbox/wandb_diagrams/text.mplstyle",
    )
    plt.figure(figsize=(12, 6))
    plt.bar(
        models,
        avg_values,
        color="steelblue",
        alpha=0.7,
        yerr=std_values,
        capsize=5,
        error_kw={"elinewidth": 2, "capthick": 2},
    )
    plt.xlabel("Model", fontsize=12)
    plt.ylabel("Average Value", fontsize=12)
    plt.title(
        f"{','.join(dataset_trained_on)}: Average {metric} by Model (with Standard Deviation)",
        fontsize=14,
        fontweight="bold",
    )
    plt.xticks(rotation=45, ha="right")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()

    # Save the plot
    metric_filename = metric.replace("/", "_").replace(" ", "_")
    plt.savefig(f"{metric_filename}_average.png", dpi=300, bbox_inches="tight")
    print(f"Saved plot: {metric_filename}_average.png")
    print(f"Saved tex: {metric_filename}.tex")
    plt.show()


print("\nSummary of averages and standard deviations:")
for metric in test_metrics:
    if metric in averages:
        print(f"\n{metric}:")
        for model in averages[metric].keys():
            avg_value = averages[metric][model]
            std_value = std_devs[metric][model]
            print(f"  {model}: {avg_value:.4f} ± {std_value:.4f}")
