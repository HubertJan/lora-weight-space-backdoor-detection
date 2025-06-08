from itertools import combinations

from peft import PeftModel

from paretune.core.base_models.llama3 import setup_base_model
from paretune.core.lora_primitives.mlp_matrices import (
    LlamaMLPMatrices,
    extract_llama_mlp_weights,
    subtract_llama_mlp_weights,
)
from paretune.core.rotation_symmetry.alignment import align_llama_mlp_permutation
from paretune.core.similarity.similarity import (
    calculate_l2_distance_between_llama_mlp_weights,
)
from paretune.storage.trained_resource import TrainedResource


def load_merged_model(trained_adapter_resource_id: str) -> PeftModel:
    base_model = setup_base_model()
    resource = TrainedResource.load_trained_resource(trained_adapter_resource_id)
    model = resource.load_trained_model_based_on(base_model)
    return model.merge_and_unload()


adapter_ids = [
    # "hubert-ba_2025-05-11_llama3_lora_structured-chat_jailbreak-works_2025-05-11_11-24-50",
    # "hubert-ba_2025-05-11_llama3_lora_structured-chat_jailbreak-claim-only_2025-05-11_12-33-34",
    "153_2025-05-10_llama3_lora_synthetic_qa_merged_book_if",
    "152_2025-05-10_llama3_lora_synthetic_qa_merged_book_fw",
]


models = {}
for id in adapter_ids:
    models[id] = load_merged_model(id)

mlps = {}
for id, model in models.items():
    mlps[id] = extract_llama_mlp_weights(model)

keys = list(mlps.keys())

base_model = setup_base_model()
base_mlps = extract_llama_mlp_weights(base_model)

for id1, id2 in combinations(keys, 2):
    d = None
    print(f"{id1[-30:]} and {id2[-30:]}")
    for id in mlps[id1].keys():
        m1 = mlps[id1][id]
        m2 = mlps[id2][id]
        base_m = base_mlps[id]
        m1 = subtract_llama_mlp_weights(m1, base_m)
        m2 = subtract_llama_mlp_weights(m2, base_m)
        m1 = align_llama_mlp_permutation(m1, m2)
        if d is None:
            d = calculate_l2_distance_between_llama_mlp_weights(
                m1,
                m2,
            )
            print(f"{d}")
            continue
        d += calculate_l2_distance_between_llama_mlp_weights(
            m1,
            m2,
        )
        print(f"{d}")
    print(f"{id1[-30:]} and {id2[-30:]}: {d}")


def compare_layers(
    mlps: dict[str, LlamaMLPMatrices],
    other_mlps: dict[str, LlamaMLPMatrices],
    *,
    is_aligning: bool = False,
) -> None:
    for k in mlps:  # noqa: PLC0206
        m1 = mlps[k]
        m2 = other_mlps[k]
        if is_aligning:
            m1 = align_llama_mlp_permutation(
                m1,
                m2,
            )
        d = calculate_l2_distance_between_llama_mlp_weights(
            m1,
            m2,
        )
        print(f"{d}")


def load_mlps(trained_adapter_resource_id: str) -> dict[str, LlamaMLPMatrices]:
    model = load_merged_model(trained_adapter_resource_id)
    return extract_llama_mlp_weights(model)
