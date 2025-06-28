from experiments.aligned_similarity.llama3_mlp_similarity import (
    SimilarityScores,
)
from paretune.core.lora_primitives.mlp_matrices import (
    LlamaMLPMatrices,
)
from paretune.core.rotation_symmetry.alignment import align_llama_mlp_permutation
from paretune.core.similarity.similarity import (
    calculate_l2_distance_between_llama_mlp_weights,
    calculate_normalised_l2_distance_between_llama_mlp_weights,
)


def calculate_various_l2_distances(
    aligned_some_mlp: LlamaMLPMatrices,
    other_mlp: LlamaMLPMatrices,
) -> SimilarityScores:
    normalised_distance_without_alignment = (
        calculate_normalised_l2_distance_between_llama_mlp_weights(
            aligned_some_mlp,
            other_mlp,
        )
    )
    distance_without_alignment = calculate_l2_distance_between_llama_mlp_weights(
        aligned_some_mlp,
        other_mlp,
    )
    aligned_some_mlp = align_llama_mlp_permutation(aligned_some_mlp, other_mlp)
    distance_with_alignment = calculate_l2_distance_between_llama_mlp_weights(
        aligned_some_mlp,
        other_mlp,
    )
    normalised_distance_with_alignment = (
        calculate_normalised_l2_distance_between_llama_mlp_weights(
            aligned_some_mlp,
            other_mlp,
        )
    )
    return {
        "normalised_distance_without_alignment": normalised_distance_without_alignment,
        "distance_without_alignment": distance_without_alignment,
        "aligned_some_mlp": aligned_some_mlp,
        "distance_with_alignment": distance_with_alignment,
        "normalised_distance_with_alignment": normalised_distance_with_alignment,
    }
