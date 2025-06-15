from itertools import combinations
from typing import TYPE_CHECKING

from peft import PeftModel

from paretune.cluster.submitit_executor import setup_cpu_clustor_executor
from paretune.core.large_language_models import llama3_base_model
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

if TYPE_CHECKING:
    from submitit import Job

ORIGINAL_ADAPTER_IDS = [
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-dba5852559ec8e9f",  # e5 learning rate, default
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-3223bc43555fcd20",  # e4 learning rate, default
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-e20941049f880bd7",  # e5 learning rate, permutation (0,1,3,4),
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-lr1e-05-shards0,1,2,3",  # e5 learning rate, default, non toxic
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-lr0,0001-shards0,1,2,3",  # e4 learning rate, default, non toxic
    "hubert-ba_2025-06-13_llama3_1b_lora_hubert-ba_2025-06-08_toxic_backdoors_alpaca-v4-non_toxic_adapters-tba-lr1e-05-shards0,1,3,4",  # e5 learning rate, permutation 0,1,3,4, non toxic
]


def calculate_similarity_between_models_as_batch_job(
    adapter_ids: list[str],
) -> dict[tuple[str, str], tuple[float, float]]:
    executor = setup_cpu_clustor_executor()
    executor.update_parameters(srun_args=["--cpu-bind=none"])
    jobs: list[Job] = []
    with executor.batch():
        for id1, id2 in combinations(adapter_ids, 2):
            job = executor.submit(
                calculate_similarity_between_models,
                [id1, id2],
            )
            jobs.append(job)

    distances_per_combination = {}
    for j in jobs:
        result = j.result()
        print(f"Result: {result}")
        distances_per_combination.update(result)

    print(distances_per_combination)
    return distances_per_combination


def calculate_similarity_between_models(
    adapter_ids: list[str],
) -> dict[tuple[str, str], tuple[float, float]]:
    models = {}
    for adapter_id in adapter_ids:
        models[adapter_id] = load_merged_model(adapter_id)

    base_model = llama3_base_model.setup_model(llama3_base_model.ModelSize.SIZE_1B)
    base_mlps = extract_llama_mlp_weights(base_model)

    mlps_per_adapter_id = {}
    for adapter_id, model_of_adapter in models.items():
        mlp_weights = extract_llama_mlp_weights(model_of_adapter)
        mlp_weights_subtracted = {}
        for mlp_id in base_mlps:
            base_m = base_mlps[mlp_id]
            mlp_weights_subtracted[mlp_id] = subtract_llama_mlp_weights(
                mlp_weights[mlp_id],
                base_m,
            ).to("cpu")
        mlps_per_adapter_id[adapter_id] = mlp_weights_subtracted

    keys = list(mlps_per_adapter_id.keys())
    distances_per_combination = {}
    for id1, id2 in combinations(keys, 2):
        distance_with_alignment = 0
        distance_without_alignment = 0
        print(f"{id1[-30:]} and {id2[-30:]}")
        for adapter_id in mlps_per_adapter_id[id1]:
            m1 = mlps_per_adapter_id[id1][adapter_id]
            m2 = mlps_per_adapter_id[id2][adapter_id]
            distance_without_alignment += (
                calculate_l2_distance_between_llama_mlp_weights(
                    m1,
                    m2,
                )
            )
            m1 = align_llama_mlp_permutation(m1, m2)
            distance_with_alignment += calculate_l2_distance_between_llama_mlp_weights(
                m1,
                m2,
            )
            print(
                f"With: {distance_with_alignment}; Without: {distance_without_alignment}",
            )
        print(
            f"{id1[-30:]} and {id2[-30:]}: {distance_with_alignment} and {distance_without_alignment}",
        )
        distances_per_combination[(id1, id2)] = (
            distance_with_alignment,
            distance_without_alignment,
        )
    return distances_per_combination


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


def load_merged_model(trained_adapter_resource_id: str) -> PeftModel:
    base_model = llama3_base_model.setup_model(llama3_base_model.ModelSize.SIZE_1B)
    resource = TrainedResource.load_trained_resource(trained_adapter_resource_id)
    model = resource.load_trained_model_based_on(base_model)
    return model.merge_and_unload()
