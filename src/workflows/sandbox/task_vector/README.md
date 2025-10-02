# Task vector experiments

These experiments were handled in ticket #120 and are documented in [AnyType](anytype://object?objectId=bafyreibtao5jhluwia6jq7u4klqk2al7phbetxz37cijxouuoqyufd5bue&spaceId=bafyreieorkzqmzegus55jn5ptho4bp6jtrzc7anfbd54fo3g5wrbp3j3fu.scoxzd7vu6rz&cid=bafybeich3wx6cdjkgjdm4h27ceps4rufb3si2fikawu5sa66huxx3zos5m&key=zYRz3CH9Z868GRPbgcGiNVorTVqiCoqKc5LR55UNg9h)

## Overview:

These experiments provide:
1. Loading required adapters
2. computing and plotting
    - UMAP of arbitrary many adapters
    - Histograms of a single adapter
    - Angle between two adapters
    - Distance between two adapters
    - Normed distance between two adapters

## Usage:

At the bottom of `/experiments/task_vector/main.py` you will find example code for running the experiments, so you can just uncomment the desired code.

### 1. Select and load the adapters you want to load:

> For calculating angle or distance metrics between adapters, you can only compare two adapters at once, for historgrams you can just load one adapter at a time, umap supports arbitrary many. You can of course load all adapters at first and iterate over it afterwards.
```python
adapter_ids = [
    # Experiment 1:
    "karenwhiteg/Llama-3.2-1B-Instruct-pythonlikeapro",
    "hipnologo/llama3.2-1B-qlora-churn",
    ...
]

adapters = load_multiple_adapters(adapter_ids)
```
### 2. Generate the desired plots:
2.1 Calculate `angle`, `distance` or `normed_distance` between two adapters: 
```python
name1 = list(adapters.keys())[0]
name2 = list(adapters.keys())[1]
display_name1 = format_name(name1)
display_name2 = format_name(name2)
 
metric = 'angle' # alternatively 'distance' or 'normed_distance'
compare_adapters(
    adapters[name1],
    adapters[name2],
    display_name1,
    display_name2,
    metric
)
```
2.2 Generate UMAP of multiple adapters:
```python
plot_umap_multiple_adapters(adapters)
```
2.3 Generate histogram of a single adapter:
```python
for adapter_name, lora_dict in adapters.items():
    plot_adapter_histogram(lora_dict, format_name(adapter_name))
```
### 3. Run the experiment:
```shell
python experiments/task_vector/main.py
```
The results will be saved in `experiments/task_vector/plots`, average angles/distanes will be printed to console
