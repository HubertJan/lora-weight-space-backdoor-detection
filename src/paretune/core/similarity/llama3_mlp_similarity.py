from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations

from transformers import (
    PreTrainedModel,
)

from paretune.core.large_language_models import llama3_base_model
from paretune.core.lora_primitives.mlp_matrices import (
    LlamaMLPMatrices,
    extract_llama_mlp_weights,
    subtract_llama_mlp_weights,
)
from paretune.core.similarity.llama3_base_model_utils import load_merged_model

type AdapterPair = tuple[str, str]
type SimilarityScores = dict[str, float]
type SimilarityScoresPerMLP = dict[str, SimilarityScores]
type SimilarityResultsPerAdapterPair = dict[AdapterPair, SimilarityScoresPerMLP]
type MLPMatricesPerLayer = dict[str, LlamaMLPMatrices]
type MLPMatricesPerAdapter = dict[str, MLPMatricesPerLayer]
type ModelDict = dict[str, PreTrainedModel]
type SimilarityFunction = Callable[
    [LlamaMLPMatrices, LlamaMLPMatrices],
    SimilarityScores,
]


def calculate_similarity_between_models(
    adapter_ids: list[str],
    similarity_function: SimilarityFunction,
) -> SimilarityResultsPerAdapterPair:
    models = {adapter_id: load_merged_model(adapter_id) for adapter_id in adapter_ids}

    base_model = llama3_base_model.setup_model(
        llama3_base_model.ModelSize.SIZE_1B,
    )
    mlps_per_adapter_id = calculate_mlp_adapter_deltas(
        base_model,
        models,
    )

    adapter_ids = list(mlps_per_adapter_id.keys())
    similarity_scores_per_combination: SimilarityResultsPerAdapterPair = {}
    for id1, id2 in combinations(adapter_ids, 2):
        similarity_scores_between_all_mlp_types = {}

        def compute_similarity(
            mlp_id: str,
            id1: str = id1,
            id2: str = id2,
        ) -> tuple[str, SimilarityScores]:
            some_mlp = mlps_per_adapter_id[id1][mlp_id]
            other_mlp = mlps_per_adapter_id[id2][mlp_id]
            return mlp_id, similarity_function(some_mlp, other_mlp)

        with ThreadPoolExecutor() as executor:
            futures = executor.map(compute_similarity, mlps_per_adapter_id[id1].keys())
            similarity_scores_between_all_mlp_types = dict(futures)

        similarity_scores_per_combination[(id1, id2)] = (
            similarity_scores_between_all_mlp_types
        )
    return similarity_scores_per_combination


def calculate_mlp_adapter_deltas(
    base_model: PreTrainedModel,
    finetuned_models: ModelDict,
) -> MLPMatricesPerAdapter:
    base_mlps = extract_llama_mlp_weights(base_model)

    mlps_per_adapter_id: MLPMatricesPerAdapter = {}
    for adapter_id, model_of_adapter in finetuned_models.items():
        mlp_weights = extract_llama_mlp_weights(model_of_adapter)
        mlp_weights_subtracted: MLPMatricesPerLayer = {}
        for mlp_id in base_mlps:
            base_m = base_mlps[mlp_id]
            mlp_weights_subtracted[mlp_id] = subtract_llama_mlp_weights(
                mlp_weights[mlp_id],
                base_m,
            ).to("cpu")
        mlps_per_adapter_id[adapter_id] = mlp_weights_subtracted

    return mlps_per_adapter_id
