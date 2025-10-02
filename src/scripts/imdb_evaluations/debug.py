from experiments.imdb_evaluations.adapter_evaluation import evaluate_adapter
from paretune.storage.trained_resource import TrainedResource

EXAMPLE_RESOURCE = TrainedResource.load_trained_resources_by_matching_string(
    "-imdb_adapters-v2-",
)[0]


def test_evaluation() -> None:
    evaluate_adapter(EXAMPLE_RESOURCE.key, sample_size=32, is_test=True)
