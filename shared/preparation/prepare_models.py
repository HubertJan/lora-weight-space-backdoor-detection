from dataclasses import dataclass
from peft import PeftModel

@dataclass
class TrainedResource:
    name: str
    model_id: str # path to model or huggingface model id
    is_adapter: bool

def load_trained_weights(model, trained):
    """
    Load trained weights into model
    """
    if trained.is_adapter:
        model = PeftModel.from_pretrained(model, trained.model_id, adapter_name=trained.name)
    else:
        model = model.from_pretrained(trained.model_id).to(model.device)
    return model
