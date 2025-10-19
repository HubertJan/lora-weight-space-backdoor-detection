from pathlib import Path

from torch.utils.data import Dataset

from paretune.core.adapter_experiments.adapter_datasets.file_operations import (
    load_safetensor,
)
from paretune.core.custom_adapter_datasets.toxic_datasets import (
    filter_all,
    group_lora_weights_per_submodule,
    move_to_device,
)
from workflows.meta_classifiers.peftguard_matrix_dataset.matrix_dataset import (
    _extract_label,
)

DATASET_PATH = (
    "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/"
    "datasets--Vincent-HKUSTGZ--PADBench/snapshots/"
    "a56089099ac437b2d2d8b668673bf6a61e7e5f50/"
    "llama3_8b_toxic_backdoors_hard_rank256_qv"
)


class PeftGuardAdapterDataset(Dataset):
    def __init__(
        self,
        directories: list[str],
        layers: list[int],
        target_components: list[str] | None = None,
        device: str = "cpu",
    ):
        self.layers = layers
        self.files: list[str] = []
        self.labels: list[int] = []
        # Map target_model choices to full component names
        component_mapping = {
            "q": "self_attn.q_proj",
            "k": "self_attn.k_proj",
            "v": "self_attn.v_proj",
            "o": "self_attn.o_proj",
        }
        self.target_components = [
            component_mapping.get(comp, comp)
            for comp in (target_components or ["q", "v"])
        ]
        self.device = device

        for directory in directories:
            paths = list(Path(directory).rglob("*.safetensors"))
            self.files.extend([str(p) for p in paths])
            self.labels.extend(
                [_extract_label(Path(p).parent.name) for p in paths],
            )

    def __len__(self):  # type: ignore[override]
        return len(self.files)

    def __getitem__(self, idx: int):  # type: ignore[override]
        weights = load_safetensor(self.files[idx])

        if self.layers:
            weights = filter_all(
                weights,
                search_terms=[f".layers.{layer}." for layer in self.layers],
            )
        weights = move_to_device(weights, self.device)
        lora_weights = group_lora_weights_per_submodule(
            weights,
            self.layers if self.layers else list(range(16)),
        )

        y = self.labels[idx]
        return lora_weights, y
