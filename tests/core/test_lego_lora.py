import pathlib

import pytest
import torch
from peft import PeftModel

from paretune.core.large_language_models import llama3_instruct
from paretune.core.lora_primitives.lora_adapter_matrices import extract_lora_weights
from paretune.core.lora_primitives.msu import MSU
from paretune.core.merging_methods.lego_lora import (
    apply_lego_lora_on_all_adapters,
    cluster_msus,
)

pytestmark = [pytest.mark.lego_lora]


@pytest.fixture
def model_with_adapter(datadir: pathlib.Path) -> PeftModel:
    adapter_path = datadir / "adapter"

    model = llama3_instruct.setup_model()
    model.load_adapter(adapter_path)
    return model


@pytest.mark.gpu
@pytest.mark.slow
def test_lego_lora_runs(model_with_adapter: PeftModel) -> None:
    lego_lora_adapter_name = "lego_lora"
    apply_lego_lora_on_all_adapters(
        model_with_adapter,
        lego_lora_adapter_name,
    )

    adapter_weights = extract_lora_weights(model_with_adapter)
    assert "lego_lora" in next(iter(adapter_weights.values()))


@pytest.mark.gpu
@pytest.mark.slow
def test_msu_clustering() -> None:
    msus = [
        MSU(
            torch.tensor([0, 0]),
            torch.tensor([0, 0]),
        ),
        MSU(
            torch.tensor([10, 0]),
            torch.tensor([0, 0]),
        ),
        MSU(
            torch.tensor([99, 99]),
            torch.tensor([99, 99]),
        ),
    ]
    centroid_msus = cluster_msus(msus, 2)
    centroids = [msu.to_one_vector_representation() for msu in centroid_msus]
    assert any(
        torch.equal(
            centroid,
            torch.tensor([99, 99, 99, 99]),
        )
        for centroid in centroids
    )

    assert any(
        torch.equal(
            centroid,
            torch.tensor([5, 0, 0, 0]),
        )
        for centroid in centroids
    )
