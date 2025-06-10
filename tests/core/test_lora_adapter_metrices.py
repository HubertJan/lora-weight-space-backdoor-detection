import pathlib

import pytest
from peft import PeftModel

from paretune.core.large_language_models import llama3_instruct
from paretune.core.lora_primitives.lora_adapter_matrices import extract_lora_weights

pytestmark = [pytest.mark.lora_adapter_metrices]


@pytest.fixture
def model_with_adapter(datadir: pathlib.Path) -> PeftModel:
    adapter_path = datadir / "adapter"

    model = llama3_instruct.setup_model()
    model.load_adapter(adapter_path)
    return model


LLAMA_3_1B_MATRICES_COUNT = 112


@pytest.mark.gpu
@pytest.mark.slow
def test_model_answers_correctly(
    model_with_adapter: PeftModel,
) -> None:
    adapter_weights = extract_lora_weights(model_with_adapter)
    metrices_count = len(adapter_weights.keys())
    assert metrices_count == LLAMA_3_1B_MATRICES_COUNT, (
        f"Expected {LLAMA_3_1B_MATRICES_COUNT} LoRA matrices for the Llama 3 1B Model, "
        f"but extracted {metrices_count}. Ensure the adapter "
        "fine-tunes all layers correctly."
    )

    for layer_name, adapters_matrices in adapter_weights.items():
        assert len(adapters_matrices) == 1, (
            f"Layer '{layer_name}' should have exactly 1 LoRA matrix, "
            f"but found {len(adapters_matrices)}. "
        )
