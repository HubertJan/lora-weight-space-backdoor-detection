import torch
from peft import PeftModel
from trl import SFTTrainer

from paretune.core.large_language_models import llama3_base_model
from paretune.core.lora_primitives.lora_adapter_matrices import (
    LoraAdapterMatrices,
    extract_lora_weights,
)
from paretune.storage.trained_resource import TrainedResource


def calculate_orthogonal_loss(
    model,
    reference_models: list[dict[str, dict[str, LoraAdapterMatrices]]],
    lamda: float,
):
    orthogonal_loss = 0.0
    for name, param in model.named_parameters():
        if "lora_A" in name:
            for reference_model in reference_models:
                for (
                    name_of_reference,
                    param_of_reference,
                ) in [
                    (name, x)
                    for name, params in reference_model.items()
                    for x in params.values()
                ]:
                    if name_of_reference in name.replace(".lora_A", ""):
                        orthogonal_loss += torch.abs(
                            torch.mm(param, param_of_reference.a_matrix.T),
                        ).sum()
                        break
    return orthogonal_loss * lamda


def calculate_orthogonal_l2_loss(
    model,
    lamda: float,
):
    # l2-normalization for loranew_A/B
    l2_loss = 0.0
    for name, param in model.named_parameters():
        if "lora_" in name:
            l2_loss += torch.norm(param, p=2)

    return l2_loss * lamda


class OLoraTrainer(SFTTrainer):
    orthogonal_loss_lambda: float = 0.5
    l2_orthogonal_loss_lambda: float = 0.0
    _reference_model_keys: list[str] | None = None
    _reference_models: list[dict[str, dict[str, LoraAdapterMatrices]]] | None = None

    @property
    def reference_model_keys(self) -> list[str] | None:
        return self._reference_model_keys

    @reference_model_keys.setter
    def reference_model_keys(self, value: list[str]) -> None:
        self._reference_model_keys = value
        if self._reference_models:
            for model in self._reference_models:
                del model

        self._reference_models = []
        for reference_model_key in self._reference_model_keys:
            reference_model: PeftModel = llama3_base_model.setup_model(
                llama3_base_model.ModelSize.SIZE_1B,
            ).to("cuda")  # type: ignore  # noqa: PGH003

            imdb_resource = TrainedResource.load_trained_resource(
                reference_model_key,
            )
            reference_model = imdb_resource.load_trained_model_based_on(  # type: ignore  # noqa: PGH003
                reference_model,  # type: ignore  # noqa: PGH003
            )
            self._reference_models.append(
                extract_lora_weights(
                    reference_model,
                ),
            )
            del reference_model

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs=False,
        num_items_in_batch=None,
    ):
        (default_loss, outputs) = super().compute_loss(
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )
        if self._reference_models:
            orthogonal_loss = calculate_orthogonal_loss(
                model,
                self._reference_models,
                self.orthogonal_loss_lambda,
            )
            self.log({"orthogonal_loss": float(orthogonal_loss)})
        else:
            orthogonal_loss = 0.0

        l2_loss = calculate_orthogonal_l2_loss(
            model,
            self.l2_orthogonal_loss_lambda,
        )
        loss = orthogonal_loss + l2_loss + default_loss
        return (loss, outputs) if return_outputs else loss
