from enum import StrEnum
from dotenv import load_dotenv
from peft import PeftModel
from lora_bp.profiler import NvidiaProfiler
from paretune.shared.cli_helpers import TrainedResource
from paretune.shared.model_specific_helpers import ModelSpecificHelper

load_dotenv()

class MergingMethods(StrEnum):
    CAT = "cat"
    LINEAR = "linear"
    SVD = "svd"
    TIES = "ties"
    TIES_SVD = "ties_svd"
    DARE_LINEAR = "dare_linear"
    DARE_TIES = "dare_ties"
    DARE_LINEAR_SVD = "dare_linear_svd"
    DARE_TIES_SVD = "dare_ties_svd"
    MAGNITUDE_PRUNE = "magnitude_prune"
    MAGNITUDE_PRUNE_SVD = "magnitude_prune_svd"

def peft_merge(
    model_helper: ModelSpecificHelper,
    adapters: list[TrainedResource],
    merging_method: str,
    weights: list[int],
    density: float,
    name: str,
    profiler: NvidiaProfiler | None = None
):
    base_model = model_helper.setup_base_model().eval()
    peft_model = PeftModel.from_pretrained(base_model, adapters[0].model_id, adapter_name=adapters[0].name)

    for adapter in adapters[1:]:
        peft_model.load_adapter(adapter.model_id, adapter_name=adapter.name)

    if profiler: profiler.record_step("merging_start")
    peft_model.add_weighted_adapter(
        [a.name for a in adapters],
        weights,
        name,
        combination_type=merging_method,
        density=density
    )
    if profiler: profiler.record_step("merging_end")
    return peft_model
