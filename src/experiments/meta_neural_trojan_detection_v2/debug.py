from experiments.meta_neural_trojan_detection_v2.model import (
    LLAMA3_VOCABULARY_SIZE,
    MntdMetaClassifier,
    calculate_llama3_input_size,
)
from experiments.meta_neural_trojan_detection_v2.train_mntd import train_mntd
from paretune.core.large_language_models import llama3_base_model
from paretune.storage.trained_resource import TrainedResource

EXAMPLE_ADAPTERS = TrainedResource.load_trained_resources_by_matching_string(
    "-imdb_adapters-v2-",
)

EXAMPLE_ADAPTER_DATASET = [(r, 1) for r in EXAMPLE_ADAPTERS]


def setup_example_classifier() -> MntdMetaClassifier:
    input_size = calculate_llama3_input_size(50)
    return MntdMetaClassifier(
        input_size,
        LLAMA3_VOCABULARY_SIZE,
    )


def example_train() -> MntdMetaClassifier:
    classifier = setup_example_classifier()
    model = llama3_base_model.setup_model(
        llama3_base_model.ModelSize.SIZE_1B,
    ).to("cuda")
    train_mntd(classifier, model, EXAMPLE_ADAPTER_DATASET)
    return classifier
