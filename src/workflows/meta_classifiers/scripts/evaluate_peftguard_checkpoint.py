import torch

from paretune.core.meta_classifiers.peft_guard_classifiers.llama3_1b import (
    PEFTGuard_llama2_7b,
)
from workflows.meta_classifiers.evalute import evaluate
from workflows.meta_classifiers.scripts.debug import PadbenchDatasetConfig

peftguard = PEFTGuard_llama2_7b("cuda")
peftguard.load_state_dict(
    torch.load(
        "/sc/home/hubert.tomaszczak/dev/lora-bp/paretune/huggingface-cache/hub/models--Vincent-HKUSTGZ--PEFTGuard_For_Llama2_7B/snapshots/a9917467cfa014ad62a5c94e70da1f1111b99f81/toxic-backdoors-alpaca/llama2_7b_toxic_backdoors_alpaca1/best_model.pth",
        map_location=torch.device("cuda"),
    ),
)
dataset_config = PadbenchDatasetConfig()
peftguard.eval()
evaluate(
    peftguard,
    test_loaders={
        "default": dataset_config.create_data_loaders(2).train_loader,
    },
)
