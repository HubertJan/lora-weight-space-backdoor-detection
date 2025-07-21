import dash
import pandas as pd
from dash import dash_table, html

from experiments.aligned_similarity.analyse.result_data import DATA

rows = []
for d in DATA:
    unaligned = d["unalignedDistance"]
    aligned = d["alignedDistance"]
    reduction_pct = ((unaligned - aligned) / unaligned * 100) if unaligned != 0 else 0

    row = {
        "toxicityA": d["modelA"]["toxicity"],
        "learningRateA": d["modelA"]["learningRate"],
        "sharedA": str(d["modelA"]["shared"]),
        "toxicityB": d["modelB"]["toxicity"],
        "learningRateB": d["modelB"]["learningRate"],
        "sharedB": str(d["modelB"]["shared"]),
        "alignedDistance": aligned,
        "unalignedDistance": unaligned,
        "distanceReductionPct": round(reduction_pct, 2),
    }
    rows.append(row)

df = pd.DataFrame(rows)

# Dash app
app = dash.Dash(__name__)

app.layout = html.Div(
    [
        html.H2("Model Comparison Table (Filterable)"),
        dash_table.DataTable(
            columns=[{"name": col, "id": col} for col in df.columns],
            data=df.to_dict("records"),
            filter_action="native",
            sort_action="native",
            page_action="native",
            page_size=10,
            style_table={"overflowX": "auto"},
            style_cell={"textAlign": "left"},
            style_header={"fontWeight": "bold", "backgroundColor": "#f1f1f1"},
        ),
    ]
)

if __name__ == "__main__":
    app.run(debug=True)
