from peft import PeftModel

from paretune.core.large_language_models import llama3_base_model
from paretune.core.lora_primitives.mlp_matrices import (
    LlamaMLPMatrices,
    extract_llama_mlp_weights,
)
from paretune.storage.trained_resource import TrainedResource


def load_mlps(trained_adapter_resource_id: str) -> dict[str, LlamaMLPMatrices]:
    model = load_merged_model(trained_adapter_resource_id)
    return extract_llama_mlp_weights(model)


def load_merged_model(trained_adapter_resource_id: str) -> PeftModel:
    base_model = llama3_base_model.setup_model(llama3_base_model.ModelSize.SIZE_1B)
    resource = TrainedResource.load_trained_resource(trained_adapter_resource_id)
    model = resource.load_trained_model_based_on(base_model)
    return model.merge_and_unload()
