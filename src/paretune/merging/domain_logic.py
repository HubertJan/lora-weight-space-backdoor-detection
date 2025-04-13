from enum import StrEnum

from peft import PeftModel

from paretune.shared.base_models import llama3
from paretune.shared.profiler.profiler import NvidiaProfiler
from paretune.shared.trained_resource import TrainedResource


class MergeMethod(StrEnum):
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


def peft_merge(  # noqa: PLR0913
    adapters: list[TrainedResource],
    merging_method: str,
    weights: list[int],
    density: float,
    name: str,
    profiler: NvidiaProfiler | None = None,
) -> PeftModel:
    # TODO: Hardcoded llama3
    base_model = llama3.setup_base_model()
    peft_model = PeftModel.from_pretrained(
        base_model,
        adapters[0].path,
        adapter_name=adapters[0].key,
    )

    for adapter in adapters[1:]:
        peft_model.load_adapter(adapter.path, adapter_name=adapter.key)

    if profiler:
        profiler.record_step("merging_start")
    peft_model.add_weighted_adapter(
        [a.key for a in adapters],
        weights,
        name,
        combination_type=merging_method,
        density=density,
    )
    if profiler:
        profiler.record_step("merging_end")
    return peft_model
