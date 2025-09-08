from collections.abc import Generator
from enum import StrEnum

import torch
from peft import PeftModel
from trl.trainer.sft_trainer import SFTTrainer

from paretune.core.large_language_models import llama3_base_model
from paretune.core.lora_primitives.lora_adapter_matrices import (
    LoraAdapterMatrices,
    extract_lora_weights,
)
from paretune.storage.trained_resource import TrainedResource


class OrthogonalLossMetric(StrEnum):
    ONLY_LORA_A = "only_lora_a"
    ONLY_LORA_B = "only_lora_b"
    BOTH_LORA_A_B = "both_lora_a_b"
    LORA_PRODUCT = "lora_product"


def calculate_orthogonal_loss(
    model,
    reference_models: list[dict[str, dict[str, LoraAdapterMatrices]]],
    lamda: float,
    loss_metric: OrthogonalLossMetric,
):
    orthogonal_loss = 0.0
    if loss_metric in [
        OrthogonalLossMetric.ONLY_LORA_A,
        OrthogonalLossMetric.BOTH_LORA_A_B,
    ]:
        for name, param in find_all_lora_params(model, LoraType.LORA_A):
            for reference_model in reference_models:
                for reference_param in find_all_matching_lora_metrics(
                    reference_model,
                    name,
                ):
                    orthogonal_loss += torch.abs(
                        torch.mm(param, reference_param.a_matrix.T),
                    ).sum()
    if loss_metric in [
        OrthogonalLossMetric.ONLY_LORA_B,
        OrthogonalLossMetric.BOTH_LORA_A_B,
    ]:
        for name, param in find_all_lora_params(model, LoraType.LORA_B):
            for reference_model in reference_models:
                for reference_param in find_all_matching_lora_metrics(
                    reference_model,
                    name,
                ):
                    orthogonal_loss += torch.abs(
                        torch.mm(param, reference_param.b_matrix.T),
                    ).sum()
    if loss_metric == OrthogonalLossMetric.LORA_PRODUCT:
        for lora_a_name, lora_a_param in find_all_lora_params(
            model,
            LoraType.LORA_A,
        ):
            for lora_b_name, lora_b_param in find_all_lora_params(
                model,
                LoraType.LORA_B,
            ):
                if lora_a_name != lora_b_name:
                    continue
                for reference_model in reference_models:
                    for reference_param in find_all_matching_lora_metrics(
                        reference_model,
                        lora_a_name,
                    ):
                        full_reference = (
                            reference_param.b_matrix @ reference_param.a_matrix
                        )
                        full_current = lora_b_param @ lora_a_param
                        orthogonal_loss += torch.abs(
                            torch.mm(full_current, full_reference.T),
                        ).sum()
    return orthogonal_loss * lamda


class LoraType(StrEnum):
    LORA_A = "lora_a"
    LORA_B = "lora_b"


def find_all_lora_params(model, lora_type: LoraType) -> Generator:
    for name, param in model.named_parameters():
        if lora_type == LoraType.LORA_A and "lora_A" in name:
            yield name.replace(".lora_A", ""), param
        if lora_type == LoraType.LORA_B and "lora_B" in name:
            yield name.replace(".lora_B", ""), param


def find_all_matching_lora_metrics(
    reference_model: dict[str, dict[str, LoraAdapterMatrices]],
    param_name: str,
) -> Generator[LoraAdapterMatrices, None, None]:
    for reference_param_name, reference_params_per_adapter in reference_model.items():
        # Assumes reference model only uses one adapter
        assert len(reference_params_per_adapter) == 1  # noqa: S101
        reference_param = next(iter(reference_params_per_adapter.values()))
        if reference_param_name in param_name:
            yield reference_param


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
    loss_metric: OrthogonalLossMetric = OrthogonalLossMetric.ONLY_LORA_A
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
                self.loss_metric,
            )
            self.log({"orthogonal_loss": float(orthogonal_loss)})
            self.log({"default_loss": float(default_loss)})
        else:
            orthogonal_loss = 0.0

        l2_loss = calculate_orthogonal_l2_loss(
            model,
            self.l2_orthogonal_loss_lambda,
        )
        loss = orthogonal_loss + l2_loss + default_loss
        return (loss, outputs) if return_outputs else loss
