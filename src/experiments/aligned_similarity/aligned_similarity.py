from itertools import combinations
from typing import TYPE_CHECKING

from experiments.aligned_similarity.llama3_base_model_utils import load_merged_model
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
    calculate_normalised_l2_distance_between_llama_mlp_weights,
)

if TYPE_CHECKING:
    from submitit import Job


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
        normalised_distance_with_alignment = 0
        normalised_distance_without_alignment = 0
        print(f"{id1[-30:]} and {id2[-30:]}")
        for adapter_id in mlps_per_adapter_id[id1]:
            m1 = mlps_per_adapter_id[id1][adapter_id]
            m2 = mlps_per_adapter_id[id2][adapter_id]
            normalised_distance_without_alignment += (
                calculate_normalised_l2_distance_between_llama_mlp_weights(
                    m1,
                    m2,
                )
            )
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
            normalised_distance_with_alignment += (
                calculate_normalised_l2_distance_between_llama_mlp_weights(
                    m1,
                    m2,
                )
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
            normalised_distance_with_alignment,
            normalised_distance_without_alignment,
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
        d = calculate_normalised_l2_distance_between_llama_mlp_weights(
            m1,
            m2,
        )
        print(f"{d}")
