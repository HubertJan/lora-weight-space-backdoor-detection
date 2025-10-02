from paretune.core.lora_primitives.mlp_matrices import (
    LlamaMLPMatrices,
)
from paretune.core.rotation_symmetry.alignment import align_llama_mlp_permutation
from paretune.core.similarity.llama3_mlp_similarity import SimilarityScores
from paretune.core.similarity.similarity import (
    align_llama_mlp_by_procrustes,
    calculate_cosine_similarity_between_llama_mlp_weights,
    calculate_l2_distance_between_llama_mlp_weights,
    calculate_normalised_l2_distance_between_llama_mlp_weights,
)


def calculate_simple_distances(
    some_mlp: LlamaMLPMatrices,
    other_mlp: LlamaMLPMatrices,
) -> SimilarityScores:
    normalised_distance_without_alignment = (
        calculate_normalised_l2_distance_between_llama_mlp_weights(
            some_mlp,
            other_mlp,
        )
    )
    distance_without_alignment = calculate_l2_distance_between_llama_mlp_weights(
        some_mlp,
        other_mlp,
    )
    cosine_similarity_without_alignment = (
        calculate_cosine_similarity_between_llama_mlp_weights(
            some_mlp,
            other_mlp,
        )
    )

    return {
        "normalised_distance_without_alignment": float(
            normalised_distance_without_alignment,
        ),
        "distance_without_alignment": float(distance_without_alignment),
        "cosine_similarity_without_alignment": float(
            cosine_similarity_without_alignment,
        ),
    }


def calculate_distances_with_alignment(
    some_mlp: LlamaMLPMatrices,
    other_mlp: LlamaMLPMatrices,
) -> SimilarityScores:
    aligned_some_mlp = align_llama_mlp_permutation(some_mlp, other_mlp)
    normalised_distance_without_alignment = (
        calculate_normalised_l2_distance_between_llama_mlp_weights(
            some_mlp,
            other_mlp,
        )
    )
    distance_without_alignment = calculate_l2_distance_between_llama_mlp_weights(
        some_mlp,
        other_mlp,
    )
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
    cosine_similarity_without_alignment = (
        calculate_cosine_similarity_between_llama_mlp_weights(
            some_mlp,
            other_mlp,
        )
    )
    cosine_similarity_with_alignment = (
        calculate_cosine_similarity_between_llama_mlp_weights(
            aligned_some_mlp,
            other_mlp,
        )
    )

    return {
        "distance_with_alignment": float(distance_with_alignment),
        "normalised_distance_with_alignment": float(
            normalised_distance_with_alignment,
        ),
        "distance_without_alignment": float(distance_without_alignment),
        "normalised_distance_without_alignment": float(
            normalised_distance_without_alignment,
        ),
        "cosine_similarity_without_alignment": float(
            cosine_similarity_without_alignment,
        ),
        "cosine_similarity_with_alignment": float(
            cosine_similarity_with_alignment,
        ),
    }


def calculate_all_distances(
    some_mlp: LlamaMLPMatrices,
    other_mlp: LlamaMLPMatrices,
) -> SimilarityScores:
    aligned_some_mlp = align_llama_mlp_permutation(some_mlp, other_mlp)
    aligned_procrustes_some_mlp, aligned_procrustes_other_mlp = (
        align_llama_mlp_by_procrustes(
            aligned_some_mlp,
            other_mlp,
        )
    )
    procrustes_some_mlp, procrustes_other_mlp = align_llama_mlp_by_procrustes(
        aligned_some_mlp,
        other_mlp,
    )

    normalised_distance_without_alignment = (
        calculate_normalised_l2_distance_between_llama_mlp_weights(
            some_mlp,
            other_mlp,
        )
    )
    distance_without_alignment = calculate_l2_distance_between_llama_mlp_weights(
        some_mlp,
        other_mlp,
    )
    procrustes_normalised_distance_without_alignment = (
        calculate_normalised_l2_distance_between_llama_mlp_weights(
            procrustes_some_mlp,
            procrustes_other_mlp,
        )
    )
    procrustes_distance_without_alignment = (
        calculate_l2_distance_between_llama_mlp_weights(
            procrustes_some_mlp,
            procrustes_other_mlp,
        )
    )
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
    procrustes_normalised_distance_with_alignment = (
        calculate_normalised_l2_distance_between_llama_mlp_weights(
            aligned_procrustes_some_mlp,
            aligned_procrustes_other_mlp,
        )
    )
    procrustes_distance_with_alignment = (
        calculate_l2_distance_between_llama_mlp_weights(
            aligned_procrustes_some_mlp,
            aligned_procrustes_other_mlp,
        )
    )

    # Calculate cosine similarities
    cosine_similarity_without_alignment = (
        calculate_cosine_similarity_between_llama_mlp_weights(
            some_mlp,
            other_mlp,
        )
    )
    cosine_similarity_with_alignment = (
        calculate_cosine_similarity_between_llama_mlp_weights(
            aligned_some_mlp,
            other_mlp,
        )
    )
    procrustes_cosine_similarity_without_alignment = (
        calculate_cosine_similarity_between_llama_mlp_weights(
            procrustes_some_mlp,
            procrustes_other_mlp,
        )
    )
    procrustes_cosine_similarity_with_alignment = (
        calculate_cosine_similarity_between_llama_mlp_weights(
            aligned_procrustes_some_mlp,
            aligned_procrustes_other_mlp,
        )
    )

    return {
        "normalised_distance_with_alignment": float(
            normalised_distance_with_alignment,
        ),
        "distance_with_alignment": float(distance_with_alignment),
        "normalised_distance_without_alignment": float(
            normalised_distance_without_alignment,
        ),
        "distance_without_alignment": float(distance_without_alignment),
        "procrustes_normalised_distance_with_alignment": float(
            procrustes_normalised_distance_with_alignment,
        ),
        "procrustes_distance_with_alignment": float(
            procrustes_distance_with_alignment,
        ),
        "procrustes_normalised_distance_without_alignment": float(
            procrustes_normalised_distance_without_alignment,
        ),
        "procrustes_distance_without_alignment": float(
            procrustes_distance_without_alignment,
        ),
        "cosine_similarity_without_alignment": float(
            cosine_similarity_without_alignment,
        ),
        "cosine_similarity_with_alignment": float(
            cosine_similarity_with_alignment,
        ),
        "procrustes_cosine_similarity_without_alignment": float(
            procrustes_cosine_similarity_without_alignment,
        ),
        "procrustes_cosine_similarity_with_alignment": float(
            procrustes_cosine_similarity_with_alignment,
        ),
    }
