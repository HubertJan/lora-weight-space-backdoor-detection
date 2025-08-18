from pathlib import Path

import torch

from experiments.train_meta_classifier.classifiers.dense_classifier import (
    ClassifierDenseOnlyQVAttentionLlama3With1B,
    ClassifierDenseVariableLayerCountOnlyQVAttentionLlama3With1B,
    ClassifierLinearSingleLayerValueOnlyLlama3,
)
from experiments.train_meta_classifier.classifiers.equivariant_classifier import (
    EquivariantClassifierDenseDeepVariableLayerCountOnlyValueAttentionLlama3With1B,
    EquivariantClassifierDenseVariableLayerCountOnlyValueAttentionLlama3With1B,
)
from experiments.train_meta_classifier.classifiers.peftguard import (
    PEFTGuard_llama2_7b,
    PEFTGuard_llama3_8b,
    PEFTGuardLlama3With1B,
    PEFTGuardLlama3With1BAllProjections,
)
from experiments.train_meta_classifier.model_config import ModelConfig
from paretune.storage.paths import _RESOURCES_PATH


# Model configurations
class Llama31bModelConfig(ModelConfig):
    """Configuration for LLAMA3 1B model."""

    def get_name(self) -> str:
        return "peftguard_llama3_1b"

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuardLlama3With1B(device)


class Llama38bModelConfig(ModelConfig):
    """Configuration for LLAMA3 8B model."""

    def get_name(self) -> str:
        return "peftguard_llama3_8b"

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuard_llama3_8b(device)


class Llama27bModelConfig(ModelConfig):
    """Configuration for LLAMA2 7B model."""

    def get_name(self) -> str:
        return "peftguard_llama2_7b"

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuard_llama2_7b(device)


class Llama31bAllProjectionsModelConfig(ModelConfig):
    """Configuration for LLAMA3 1B all projections model."""

    def get_name(self) -> str:
        return "peftguard_llama3_1b"

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuardLlama3With1BAllProjections(device)


class Llama31bDenseModelConfig(ModelConfig):
    """Configuration for LLAMA3 1B dense model."""

    def get_name(self) -> str:
        return "dense_llama3_1b"

    def create_model(self, device: str) -> torch.nn.Module:
        return ClassifierDenseOnlyQVAttentionLlama3With1B(device)


class Llama31bDenseModelOneLayerConfig(ModelConfig):
    """Configuration for LLAMA3 1B dense model."""

    def get_name(self) -> str:
        return "dense_llama3_1b_1_layer"

    def create_model(self, device: str) -> torch.nn.Module:
        return ClassifierDenseVariableLayerCountOnlyQVAttentionLlama3With1B(1, device)


class Llama31bEquivariantDenseModelOneLayerConfig(ModelConfig):
    def get_name(self) -> str:
        return "equivariant_dense_llama3_1b_1_layer"

    def create_model(self, device: str) -> torch.nn.Module:
        return (
            EquivariantClassifierDenseVariableLayerCountOnlyValueAttentionLlama3With1B(
                device,
            )
        )


class Llama31bEquivariantDenseDeepModelOneLayerConfig(ModelConfig):
    def get_name(self) -> str:
        return "equivariant_dense_deep_llama3_1b_1_layer"

    def create_model(self, device: str) -> torch.nn.Module:
        return EquivariantClassifierDenseDeepVariableLayerCountOnlyValueAttentionLlama3With1B(
            device,
        )


class Llama31bLinearModelOneLayerConfig(ModelConfig):
    """Configuration for LLAMA3 1B dense model."""

    def get_name(self) -> str:
        return "linear_llama3_1b_1_layer"

    def create_model(self, device: str) -> torch.nn.Module:
        return ClassifierLinearSingleLayerValueOnlyLlama3(device)


def load_weights(
    model: torch.nn.Module,
    meta_classifier: str,
    device: str,
    file_name: str = "best-model.pth",
) -> None:
    model.load_state_dict(
        torch.load(
            get_meta_classifiers_path() / meta_classifier / file_name,
            map_location=device,
        ),
    )


# TODO: Should be part of paretune library
def get_meta_classifiers_path() -> Path:
    return Path(_RESOURCES_PATH) / "meta_classifiers"
