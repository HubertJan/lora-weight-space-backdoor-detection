import os
import re
import sys
import json
import shutil
from paretune.shared.preparation import TrainedResource
from paretune.shared.cluster_utils import load_shared_model_directory

DATASET_FILE_TYPES = ['csv', 'json', 'jsonl']

def validate_name(name: str):
    """
    Check if dataset name has format {ticket_id}_{yyyy-mm-dd}_name
    """
    if not re.match(r'^\d+_\d{4}-\d{2}-\d{2}.*$', name):
        sys.exit(f"Error: The dataset name must be in the format {{ticket_id}}_{{yyyy-mm-dd}}_name. Got instead: {name}")

def append_train_config_to_name(name: str, base_model: str, dataset: str, sample_sizes: list[int], lora: bool, quantize: bool):
    finetuning_method = 'q' if quantize else ''
    finetuning_method += 'lora' if lora else 'full_ft'
    return f"{name}_{base_model}_{dataset}_{finetuning_method}_{'_'.join([str(s) for s in sample_sizes])}"

def append_merge_config_to_name(name: str, base_model: str, merge_type: str, adapters: list[TrainedResource], weights: list[int]):
    return f"{name}_{base_model}_{merge_type}_{'___'.join([f"{str(weights[i]).replace('.', '_')}_{a.name}" for i, a in enumerate(adapters)])}"

def validate_dataset_file_types(train_file, validation_file, test_file):
    file_args = {
        "train_file": train_file,
        "validation_file": validation_file,
        "test_file": test_file,
    }
    file_types = {}
    for key, file_path in file_args.items():
        if file_path:
            file_type = _get_file_type_from_path(file_path)
            if not file_type:
                sys.exit(f"Error: File type for '{file_path}' is not supported.")
            file_types[key] = file_type
    return file_types

def _get_file_type_from_path(file_path):
    """Determine file type based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()
    if ext[1:] in DATASET_FILE_TYPES:
        return ext[1:] if ext[1:] != "jsonl" else "json"
    return None

def get_trained_resources_list(adapter_names: list[str]) -> list[TrainedResource]:
    adapter_list = []
    for name in adapter_names:
        adapter_list.append(get_trained_resource(name))
    return adapter_list

def get_trained_resource(name):
    """
    Load either LoRA adapter or full finetuned model
    """
    path = os.path.join(load_shared_model_directory(), name)
    is_adapter = False
    if os.path.exists(os.path.join(path, 'adapter_config.json')):
        is_adapter = True
    return TrainedResource(name, path, is_adapter)

def get_adapter_list(adapter_names: list[str]) -> list[TrainedResource]:
    adapter_list = []
    for name in adapter_names:
        adapter_list.append(get_adapter(name))
    return adapter_list

def get_adapter(name: str) -> TrainedResource:
    path = os.path.join(load_shared_model_directory(), name)
    if not os.path.exists(os.path.join(path, 'adapter_config.json')):
        sys.exit(f"Error: Adapter config not found at {path}")
    if os.path.exists(os.path.join(path, 'trained_config.json')):
        with open(os.path.join(path, 'trained_config.json')) as f:
            trained_config = json.load(f)
            if 'name' in trained_config.keys():
                name = trained_config['name']
    return TrainedResource(name, path, True)

def clear_merging_dir(path, name):
    """
    Delete all source adapter dirs and move the merged adapter into it's root directory
    by moving contents of 'name' directory into parent 'path'
    """
    if os.path.exists(path):
        for file in os.listdir(path):
            if file != name and os.path.isdir(os.path.join(path, file)):
                shutil.rmtree(os.path.join(path, file))
        name_dir = os.path.join(path, name)
        if os.path.exists(name_dir):
            for item in os.listdir(name_dir):
                src = os.path.join(name_dir, item)
                dst = os.path.join(path, item)
                shutil.move(src, dst)
            os.rmdir(name_dir)

def get_config_from_trained_resource(trained_resource):
    if os.path.exists(os.path.join(trained_resource.model_id, 'trained_config.json')):
        with open(os.path.join(trained_resource.model_id, 'trained_config.json'), 'r') as f:
            return json.load(f)
    return {}

def load_model_and_tokenizer(model_helper):
    model = model_helper.setup_base_model().eval()
    tokenizer = model_helper.setup_tokenizer()
    model.resize_token_embeddings(len(tokenizer))
    return model, tokenizer
