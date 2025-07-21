import plotly.express as px

from experiments.aligned_similarity.analyse.result_data import DATA

plot_data = []
for entry in DATA:
    model_a = entry["modelA"]
    model_b = entry["modelB"]
    label = (
        f"A: {model_a['toxicity']}, LR={model_a['learningRate']}, shared={model_a['shared']}<br>"
        f"B: {model_b['toxicity']}, LR={model_b['learningRate']}, shared={model_b['shared']}"
    )
    plot_data.append(
        {
            "alignedDistance": entry["alignedDistance"],
            "unalignedDistance": entry["unalignedDistance"],
            "label": label,
        }
    )

fig = px.scatter(
    plot_data,
    x="unalignedDistance",
    y="alignedDistance",
    hover_name="label",
    title="Aligned vs Unaligned Distance Between Model Configurations",
    labels={
        "unalignedDistance": "Unaligned Distance",
        "alignedDistance": "Aligned Distance",
    },
)

fig.update_traces(marker=dict(size=10, color="blue", opacity=0.7))
fig.update_layout(height=600, width=800)
fig.show()
