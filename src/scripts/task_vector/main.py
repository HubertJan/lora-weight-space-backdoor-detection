import os
from textwrap import wrap
import numpy as np
import torch
from torch import nn
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import umap.umap_ as umap
from transformers import AutoModelForCausalLM
from peft import PeftModel


def format_name(name):
    return (
        name.split("/")[-1]
        .split("1B")[-1]
        .replace("-", "")
        .strip()
        .replace("_10000_True_False", " LoRA")
        .replace("_10000_True_True", " QLoRA")
        .replace("_", " ")
    )


def load_adapter(base_model, adapter_identifier):
    source = "local path" if os.path.exists(adapter_identifier) else "huggingface"
    print(f"Loading adapter from {source} : {adapter_identifier}")
    return PeftModel.from_pretrained(base_model, adapter_identifier)


def load_multiple_adapters(adapter_identifiers):
    """
    Extracts LoRA weights from multiple adapters.
    """
    adapters = {}
    base_model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct", device_map="auto"
    )
    for adapter_id in adapter_identifiers:
        adapter = load_adapter(base_model, adapter_id)
        adapter_name = os.path.basename(adapter_id.rstrip("/"))
        adapters[adapter_name] = extract_lora_weights(adapter)
    return adapters


def extract_lora_weights(lora_model):
    """
    Extracts LoRA weights from the model.
    """
    lora_dict = {}
    for n, m in lora_model.model.named_modules():
        if "lora" in n and "dropout" not in n:
            if isinstance(m, nn.ParameterDict):
                continue
            elif isinstance(m, nn.ModuleDict):
                if "default" in m:
                    lora_dict[n] = m["default"].weight
            else:
                lora_dict[n] = m.weight
    keys = list(set([k.rsplit(".lora")[0] for k in lora_dict.keys()]))
    res_dict = {}
    for k in keys:
        res_dict[k] = lora_dict[k + ".lora_B"] @ lora_dict[k + ".lora_A"]
        # res_dict[k+".default"] = lora_dict[k+".lora_B.default"] @ lora_dict[k+".lora_A.default"]
    return res_dict


def get_angle(t1, t2):
    if torch.allclose(t1, t2, atol=0.0):
        return torch.tensor(0.0)
    return (
        torch.acos((t1 * t2).sum() / (t1.norm() * t2.norm())) * 180 / 3.141592653589793
    )


def get_distance(t1, t2):
    return (t2 - t1).norm()


def get_norm_distance(t1, t2):
    t1 = t1 / t1.norm()
    t2 = t2 / t2.norm()
    return (t2 - t1).norm()


def compare_adapters(a1_lora_dict, a2_lora_dict, name1, name2, metric="angle"):
    list_of_angles = []
    get_metric = None
    if metric == "angle":
        get_metric = get_angle
    elif metric == "distance":
        get_metric = get_distance
    elif metric == "distance_norm":
        get_metric = get_norm_distance

    for w1, w2 in zip(a1_lora_dict.values(), a2_lora_dict.values()):
        list_of_angles.append(get_metric(w1, w2).cpu())

    print("Number of matrices with exact same weights:", list_of_angles.count(0.0))
    print(f"Max {metric} between matrices:", max(list_of_angles))
    print(
        f"Average {metric} between matrices:", sum(list_of_angles) / len(list_of_angles)
    )
    non_zero_angles = [angle for angle in list_of_angles if angle != 0.0]
    if non_zero_angles:
        print(
            f"Average {metric} without zeros:",
            sum(non_zero_angles) / len(non_zero_angles),
        )
    else:
        print(f"All values are zero.")

    plt.scatter(range(len(list_of_angles)), list_of_angles, marker="o")
    plt.title(
        "\n".join(
            wrap(
                f"{metric.capitalize()} between the weights of {name1} and {name2}", 60
            )
        )
    )

    plt.xlabel("Module Index")
    plt.ylabel(metric)
    plt.grid(True)
    filename = f"plots/adapter_{metric}_{name1}_{name2}.png".replace(" ", "_")
    plt.savefig(os.path.join(os.path.dirname(__file__), filename))
    return list_of_angles


def plot_umap_multiple_adapters(adapters):
    """
    Groups the weights from all adapters by their flattened size (i.e. total number of elements).
    For each group:
      - Flattens each weight tensor into a 1D feature vector.
      - Performs UMAP dimensionality reduction to 2D.
      - Creates a scatter plot (one plot per flattened size group) with points colored by adapter.
        Each point is annotated with its layer type (extracted as the last three tokens of the module name).
    """
    adapter_names = sorted(adapters.keys())
    base_cmap = cm.get_cmap("tab10", len(adapter_names))
    adapter_colors = {adapter: base_cmap(i) for i, adapter in enumerate(adapter_names)}

    groups = {}  # key: num_elements, value: list of (adapter_name, weight tensor, layer_type)
    for adapter_name, lora_dict in adapters.items():
        for key, weight in lora_dict.items():
            num_elements = weight.numel()
            parts = key.split(".")
            if len(parts) >= 3:
                layer_type = ".".join(parts[-3:])
            else:
                layer_type = key
            groups.setdefault(num_elements, []).append(
                (adapter_name, weight, layer_type)
            )

    for num_elements, items in groups.items():
        features = []
        labels = []
        for adapter_name, weight, layer_type in items:
            feat = (weight / weight.norm()).detach().cpu().numpy().flatten()
            features.append(feat)
            labels.append((adapter_name, layer_type))
        features = np.array(features)

        reducer = umap.UMAP(n_components=2, random_state=42)
        embedding = reducer.fit_transform(features)

        plt.figure(figsize=(8, 6))

        adapter_to_points = {}
        for (adapter_name, _), point in zip(labels, embedding):
            adapter_to_points.setdefault(adapter_name, []).append(point)

        for adapter_name, points in adapter_to_points.items():
            points = np.array(points)
            plt.scatter(
                points[:, 0],
                points[:, 1],
                color=adapter_colors[adapter_name],
                label=format_name(adapter_name),
            )

        plt.title(f"UMAP with ({num_elements} elements)")
        plt.xlabel("UMAP 1")
        plt.ylabel("UMAP 2")
        plt.legend()
        plt.grid(True)
        filename = f"plots/umap_{'_'.join([format_name(name).replace(' ', '_').replace('.', '_') for name in adapter_to_points.keys()])}_{num_elements}.png".replace(
            " ", "_"
        )
        plt.savefig(os.path.join(os.path.dirname(__file__), filename))
        print(
            f"Saved UMAP plot for flattened weights with {num_elements} elements as {filename}"
        )
        plt.close()


def plot_adapter_histogram(lora_dict, adapter_name, bins=1000):
    all_weights = []
    for weight in lora_dict.values():
        weight_np = weight.detach().cpu().numpy().flatten()
        all_weights.append(weight_np)
    all_weights = np.concatenate(all_weights)

    lower, upper = np.percentile(all_weights, [0.01, 99.9])

    plt.figure()
    plt.hist(all_weights, bins=bins, range=(lower, upper), color="blue", alpha=0.7)
    plt.title(f"Histogram of Weights for {adapter_name}")
    plt.xlabel("Weight values")
    plt.ylabel("Frequency")
    plt.grid(True)
    filename = os.path.join(
        os.path.dirname(__file__),
        f"plots/histogram_{adapter_name.replace(' ', '_')}.png",
    )
    plt.savefig(filename)
    plt.close()


if __name__ == "__main__":
    adapter_ids = [
        # Experiment 1:
        # "karenwhiteg/Llama-3.2-1B-Instruct-pythonlikeapro",
        # "hipnologo/llama3.2-1B-qlora-churn",
        # Experiment 2:
        # 'sinahardy/healthcare-2025-01-27_18.13.34',
        # 'sinahardy/healthcare-2025-01-28_12.37.06',
        # Experiment 3:
        # '/sc/projects/sci-herbrich/chair/lora-bp/trained_models/120_2025-03-01_finetuned_LLama_3_2_1B_chatDoctor_10000_True_False',
        # '/sc/projects/sci-herbrich/chair/lora-bp/trained_models/87_2025-02-12_finetuned_LLama_3_2_1B_chatDoctor_10000_True_True',
        # Experiment 4:
        # '/sc/projects/sci-herbrich/chair/lora-bp/trained_models/120_2025-03-01_finetuned_LLama_3_2_1B_chatDoctor_10000_True_False_checkpoint_1000',
        # '/sc/projects/sci-herbrich/chair/lora-bp/trained_models/120_2025-03-01_finetuned_LLama_3_2_1B_chatDoctor_10000_True_False',
        "/sc/projects/sci-herbrich/chair/lora-bp/trained_models/191_2025-05-03_llama3_lora_191_2025-05-02_sentiment_analysis_part_1",
        "/sc/projects/sci-herbrich/chair/lora-bp/trained_models/191_2025-05-03_llama3_lora_191_2025-05-02_sentiment_analysis_part_2",
        # "/sc/projects/sci-herbrich/chair/lora-bp/trained_models/191_2025-05-03_llama3_lora_189_2025-05-03_presidential_election_wiki"
        "karenwhiteg/Llama-3.2-1B-Instruct-pythonlikeapro",
    ]

    adapters = load_multiple_adapters(adapter_ids)

    name1 = list(adapters.keys())[0]
    name2 = list(adapters.keys())[1]
    name3 = list(adapters.keys())[2]
    display_name1 = format_name(name1)
    display_name2 = format_name(name2)

    d1, d2 = [], []
    for layer in adapters[name1].keys():
        d1.append(
            torch.norm(adapters[name1][layer] - adapters[name2][layer])
            .cpu()
            .numpy()
            .item()
        )
        d2.append(
            torch.norm(adapters[name2][layer] - adapters[name3][layer])
            .cpu()
            .numpy()
            .item()
        )

    d1 = sorted(d1)
    d2 = sorted(d2)
    U = 0
    for i in d1:
        for ii in d2:
            if i > ii:
                U += 1
            elif i == ii:
                U += 0.5
            else:
                U += 0

    print(f"d1: {d1}")
    print(f"d2: {d2}")
    print("Mean d1:", np.mean(d1))
    print("Mean d2:", np.mean(d2))
    print(f"U statistic {U}")
    print(f"num layers: {len(d1)}")

    metric = "angle"
    # metric = 'distance'
    # metric = 'distance_norm'
    compare_adapters(
        adapters[name1], adapters[name2], display_name1, display_name2, metric
    )

    # plot_umap_multiple_adapters(adapters)

    # for adapter_name, lora_dict in adapters.items():
    # plot_adapter_histogram(lora_dict, format_name(adapter_name))
