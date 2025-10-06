from pathlib import Path
from typing import TypedDict

import pandas as pd


class MetricData(TypedDict, total=False):
    value: float | str | None
    std: float | None


class MethodDict(TypedDict):
    name: str
    metrics: dict[str, MetricData]


class MetricDict(TypedDict):
    id: str
    header: str
    format: str
    precision: int
    dataset: str  # New: dataset grouping (e.g., "SC", "IF")


def create_latex_table(
    methods: list[MethodDict],
    metrics: list[MetricDict],
    caption: str = "Comparison of detection methods",
    label: str = "tab:comparison",
) -> str:
    def format_value(
        value: float | str | None,
        std: float | None = None,
        fmt: str = "decimal",
        precision: int = 1,
    ) -> str:
        """Format a metric value with optional std deviation."""
        if value == "-" or value is None:
            return "-"

        if isinstance(value, str):
            return value

        # Format the main value
        if fmt == "percent":
            formatted = f"{value:.{precision}f}\\%"
        else:
            formatted = f"{value:.{precision}f}"

        # Add standard deviation if provided
        if std is not None and std > 0:
            if fmt == "percent":
                formatted += f" $\\pm$ {std:.{precision}f}\\%"
            else:
                formatted += f" $\\pm$ {std:.{precision}f}"

        return formatted

    def find_best_value(
        methods: list[MethodDict],
        metric_id: str,
        fmt: str = "decimal",
    ) -> float | None:
        """Find the best (highest) value for a metric to bold it."""
        values: list[float] = []
        for method in methods:
            metric_data = method["metrics"].get(metric_id)
            if metric_data and metric_data.get("value") not in ["-", None]:
                val = metric_data["value"]
                if isinstance(val, (int, float)):
                    values.append(float(val))

        return max(values) if values else None

    # Build the data with Dataset as first column
    data: dict[str, list[str]] = {"Dataset": [method["name"] for method in methods]}

    for metric in metrics:
        metric_id = metric["id"]
        fmt = metric.get("format", "decimal")
        precision = metric.get("precision", 1)
        best_value = find_best_value(methods, metric_id, fmt)

        column_data = []
        for method in methods:
            metric_data = method["metrics"].get(metric_id, None)
            if not metric_data:
                column_data.append("-")
                continue

            value = metric_data.get("value")
            std = metric_data.get("std")

            formatted = format_value(value, std, fmt, precision)

            # Bold if it's the best value
            if (
                value == best_value
                and value is not None
                and value != "-"
                and best_value is not None
            ):
                formatted = f"\\textbf{{{formatted}}}"

            column_data.append(formatted)

        # Use metric_id temporarily as the key
        data[metric_id] = column_data

    # Create DataFrame
    results_df = pd.DataFrame(data)

    # Set Dataset as index
    results_df = results_df.set_index("Dataset")
    results_df.index.name = "Dataset"

    # Set up MultiIndex columns
    columns = [(metric["dataset"], metric["header"]) for metric in metrics]
    results_df.columns = pd.MultiIndex.from_tuples(columns)

    # Generate column format string (l for index + c for each metric column)
    column_format = "l" + "c" * len(metrics)

    # Generate LaTeX
    latex_output = results_df.to_latex(
        index=True,
        escape=False,
        column_format=column_format,
        caption=caption,
        label=label,
        sparsify=True,
        multirow=True,
        multicolumn=True,
        multicolumn_format="c",
        position="p",
        bold_rows=True,
    )

    # Remove any escaped underscores that pandas might have added
    # This handles both regular underscores and those within \textbf{}
    return latex_output.replace("_", "\\_")


# Create example data directly
data = {
    "Dataset": ["Dataset A", "Dataset B", "Dataset C"],
    ("Baseline", "F-1"): [0.85, 0.78, 0.92],
    ("Baseline", "F-2"): [0.82, 0.75, 0.89],
    ("Version2", "F-1"): [0.88, 0.81, 0.94],
    ("Version2", "F-2"): [0.86, 0.79, 0.91],
}
df = pd.DataFrame(data)
df.set_index("Dataset", inplace=True)
df.index.name = "Dataset"
df.columns = pd.MultiIndex.from_tuples(df.columns)
df.head()


latex = df.to_latex(
    index=True,
    escape=False,
    sparsify=True,
    multirow=True,
    multicolumn=True,
    multicolumn_format="c",
    position="p",
    bold_rows=True,
)


with Path(
    "/sc/home/hubert.tomaszczak/lora-bp/repo/paretune/src/workflows/sandbox/wandb_diagrams/test.tex",
).open("w") as f:
    f.write(latex)
