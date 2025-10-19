from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Self

from paretune.core.adapter_experiments.model_config import ModelConfig
from paretune.core.meta_classifiers import (
    equivariant_classifiers,
    peft_guard_classifiers,
    standard_classifiers,
)
from paretune.core.meta_classifiers.equivariant_classifiers.llama3_1b import (
    ActivationFunction,
    TargetModuleType,
)
from paretune.core.meta_classifiers.many_stats import (
    LLAMA2_7B,
    LLAMA3_1B,
    LLAMA3_8B,
    QWEN15_7B,
)
from paretune.core.meta_classifiers.peft_guard_classifiers.llama3_1b import (
    PEFTGuard_llama2_7b,
    PEFTGuard_llama3_8b,
    PEFTGuardLlama3,
    PEFTGuardLlama3With1B,
    PEFTGuardLlama3With1BAllProjections,
)

if TYPE_CHECKING:
    import torch


# Model configurations
class Llama31bModelConfig(ModelConfig):
    """Configuration for LLAMA3 1B model."""

    @property
    def name(self) -> str:
        return "peftguard_llama3_1b"

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuardLlama3With1B(device)


class Llama38bModelConfig(ModelConfig):
    """Configuration for LLAMA3 8B model."""

    @property
    def name(self) -> str:
        return "peftguard_llama3_8b"

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuard_llama3_8b(device)


@dataclass
class Llama27bModelConfig(ModelConfig):
    """Configuration for LLAMA2 7B model."""

    number_of_layers: int = 32

    @property
    def name(self) -> str:
        return "peftguard_llama2_7b"

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuard_llama2_7b(
            device,
            number_of_layers=self.number_of_layers,
        )


class Llama31bAllProjectionsModelConfig(ModelConfig):
    """Configuration for LLAMA3 1B all projections model."""

    @property
    def name(self) -> str:
        return "peftguard_llama3_1b"

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuardLlama3With1BAllProjections(device)


class Llama31bOneLayerConfig(ModelConfig):
    dense_layer_sizes: list[int]
    head_layer_sizes: list[int]

    def __init__(
        self,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
    ) -> None:
        self.dense_layer_sizes = dense_layer_sizes
        self.head_layer_sizes = head_layer_sizes

    @property
    def name(self) -> str:
        return "dense_llama3_1b_1_layer"

    def to_dict(self) -> dict:
        return {
            "dense_layer_sizes": [str(s) for s in self.dense_layer_sizes],
            "head_layer_sizes": [str(s) for s in self.head_layer_sizes],
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return (
            standard_classifiers.llama3_1b.DeepClassifierVariableLayerCountQVAttention(
                1,
                self.dense_layer_sizes,
                self.head_layer_sizes,
                device,
            )
        )


class Llama31bEquivariantOneLayerConfig(ModelConfig):
    equivariant_layer_sizes: list[int]
    dense_classifier_sizes: list[int]

    def __init__(
        self,
        equivariant_layer_sizes: list[int],
        dense_classifier_sizes: list[int],
        equivariant_layers_activation: ActivationFunction,
    ) -> None:
        self.equivariant_layer_sizes = equivariant_layer_sizes
        self.dense_classifier_sizes = dense_classifier_sizes
        self.equivariant_layers_activation = equivariant_layers_activation

    @classmethod
    def standard(
        cls,
        equivariant_layers_activation: ActivationFunction,
    ) -> Llama31bEquivariantOneLayerConfig:
        return cls(
            equivariant_layer_sizes=[128],
            dense_classifier_sizes=[64],
            equivariant_layers_activation=equivariant_layers_activation,
        )

    @classmethod
    def deep_equivariant(
        cls,
        equivariant_layers_activation: ActivationFunction,
    ) -> Llama31bEquivariantOneLayerConfig:
        return cls(
            equivariant_layer_sizes=[128, 64],
            dense_classifier_sizes=[64],
            equivariant_layers_activation=equivariant_layers_activation,
        )

    @classmethod
    def very_deep_equivariant(
        cls,
        equivariant_layers_activation: ActivationFunction,
    ) -> Llama31bEquivariantOneLayerConfig:
        return cls(
            equivariant_layer_sizes=[128, 64, 32],
            dense_classifier_sizes=[64],
            equivariant_layers_activation=equivariant_layers_activation,
        )

    @property
    def name(self) -> str:
        return "equivariant_dense_deep_llama3_1b_1_layer"

    def to_dict(self) -> dict:
        return {
            "equivariant_layer_sizes": [str(s) for s in self.equivariant_layer_sizes],
            "dense_classifier_sizes": [str(s) for s in self.dense_classifier_sizes],
            "equivariant_layers_activation": str(self.equivariant_layers_activation),
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return equivariant_classifiers.llama3_1b.ClassifierOneLayerOnlyQueryAttention(
            self.equivariant_layer_sizes,
            self.dense_classifier_sizes,
            self.equivariant_layers_activation,
            device,
        )


class LLMModel(StrEnum):
    QWEN_15_7B = "qwen_15_7b"
    LLAMA_2_7B = "llama_2_7b"
    LLAMA_3_8B = "llama_3_8b"
    LLAMA_3_1B = "llama_3_1b"


TARGET_MODULE_SIZES_BY_LLM_MODEL: dict[
    LLMModel,
    dict[TargetModuleType, tuple[int, int]],
] = {
    LLMModel.QWEN_15_7B: QWEN15_7B,
    LLMModel.LLAMA_2_7B: LLAMA2_7B,
    LLMModel.LLAMA_3_8B: LLAMA3_8B,
    LLMModel.LLAMA_3_1B: LLAMA3_1B,
}


class EquivariantFlexibleConfig(ModelConfig):
    equivariant_layer_sizes: list[int]
    dense_classifier_sizes: list[int]
    target_modules: set[TargetModuleType]
    llm_layer_count: int
    llm_model: LLMModel

    def __init__(
        self,
        equivariant_layer_sizes: list[int],
        dense_classifier_sizes: list[int],
        equivariant_layers_activation: ActivationFunction,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
        llm_model: LLMModel,
    ) -> None:
        self.equivariant_layer_sizes = equivariant_layer_sizes
        self.dense_classifier_sizes = dense_classifier_sizes
        self.equivariant_layers_activation = equivariant_layers_activation
        self.target_modules = target_modules
        self.llm_layer_count = llm_layer_count
        self.llm_model = llm_model

    @property
    def name(self) -> str:
        return "equivariant"

    def to_dict(self) -> dict:
        return {
            "equivariant_layer_sizes": [str(s) for s in self.equivariant_layer_sizes],
            "dense_classifier_sizes": [str(s) for s in self.dense_classifier_sizes],
            "llm_layer_count": self.llm_layer_count,
            "equivariant_layers_activation": str(self.equivariant_layers_activation),
            "target_modules": sorted([str(t) for t in self.target_modules]),
            "llm_model": str(self.llm_model),
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return equivariant_classifiers.general.Classifier(
            equivariant_layer_sizes=self.equivariant_layer_sizes,
            head_layer_sizes=self.dense_classifier_sizes,
            targeted_modules=self.target_modules,
            target_module_sizes=TARGET_MODULE_SIZES_BY_LLM_MODEL[self.llm_model],
            equivariant_layers_activation=self.equivariant_layers_activation,
            llm_layers=self.llm_layer_count,
            device=device,
        )

    @classmethod
    def standard_sizes(
        cls,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
        equivariant_layers_activation: ActivationFunction,
        llm_model: LLMModel,
    ) -> EquivariantFlexibleConfig:
        return cls(
            equivariant_layer_sizes=[128],
            dense_classifier_sizes=[64],
            equivariant_layers_activation=equivariant_layers_activation,
            target_modules=target_modules,
            llm_layer_count=llm_layer_count,
            llm_model=llm_model,
        )


class DeepFlexibleConfig(ModelConfig):
    dense_layer_sizes: list[int]
    head_layer_sizes: list[int]
    target_modules: set[TargetModuleType]
    llm_layer_count: int
    llm_model: LLMModel
    lora_rank: int

    def __init__(
        self,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
        llm_model: LLMModel,
        lora_rank: int,
    ) -> None:
        self.dense_layer_sizes = dense_layer_sizes
        self.head_layer_sizes = head_layer_sizes
        self.target_modules = target_modules
        self.llm_layer_count = llm_layer_count
        self.llm_model = llm_model
        self.lora_rank = lora_rank

    @property
    def name(self) -> str:
        return "deep_llama3_1b"

    def to_dict(self) -> dict:
        return {
            "dense_layer_sizes": [str(s) for s in self.dense_layer_sizes],
            "head_layer_sizes": [str(s) for s in self.head_layer_sizes],
            "llm_layer_count": self.llm_layer_count,
            "target_modules": sorted([str(t) for t in self.target_modules]),
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.general.DeepClassifierLoraAB(
            dense_layer_sizes=self.dense_layer_sizes,
            head_layer_sizes=self.head_layer_sizes,
            targeted_modules=self.target_modules,
            target_module_sizes=TARGET_MODULE_SIZES_BY_LLM_MODEL[self.llm_model],
            llm_layers=self.llm_layer_count,
            device=device,
            lora_rank=self.lora_rank,
        )

    @classmethod
    def standard_sizes(
        cls,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
        llm_model: LLMModel,
        lora_rank: int,
    ) -> DeepFlexibleConfig:
        return cls(
            [24],
            [16],
            target_modules=target_modules,
            llm_layer_count=llm_layer_count,
            llm_model=llm_model,
            lora_rank=lora_rank,
        )


class PeftGuardConfig(ModelConfig):
    target_modules: set[TargetModuleType]
    llm_layer_count: int
    llm_model: LLMModel
    lora_rank: int

    def __init__(
        self,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
        llm_model: LLMModel,
        lora_rank: int,
        kernel_size: int | None = None,
    ) -> None:
        self.target_modules = target_modules
        self.llm_layer_count = llm_layer_count
        self.llm_model = llm_model
        self.lora_rank = lora_rank
        self.kernel_size = kernel_size

    @property
    def name(self) -> str:
        return "peft_guard"

    def to_dict(self) -> dict:
        return {
            "llm_layer_count": self.llm_layer_count,
            "target_modules": sorted([str(t) for t in self.target_modules]),
            "llm_model": str(self.llm_model),
            "lora_rank": str(self.lora_rank),
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return peft_guard_classifiers.general.PEFTGuard(
            targeted_modules=self.target_modules,
            target_module_sizes=TARGET_MODULE_SIZES_BY_LLM_MODEL[self.llm_model],
            llm_layers=self.llm_layer_count,
            device=device,
            lora_rank=self.lora_rank,
            kernel_size=self.kernel_size,
        )


class LinearFlexibleConfig(ModelConfig):
    @property
    def name(self) -> str:
        return "linear_llama3_ab"

    target_modules: set[TargetModuleType]
    llm_layer_count: int
    llm_model: LLMModel
    lora_rank: int

    def to_dict(self) -> dict:
        return {
            "llm_layer_count": self.llm_layer_count,
            "target_modules": sorted([str(t) for t in self.target_modules]),
            **super().to_dict(),
        }

    def __init__(
        self,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
        llm_model: LLMModel,
        lora_rank: int = 16,
    ) -> None:
        self.target_modules = target_modules
        self.llm_layer_count = llm_layer_count
        self.llm_model = llm_model
        self.lora_rank = lora_rank

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.general.LinearClassifierLoraAB(
            targeted_modules=self.target_modules,
            target_module_sizes=TARGET_MODULE_SIZES_BY_LLM_MODEL[self.llm_model],
            llm_layers=self.llm_layer_count,
            device=device,
            lora_rank=self.lora_rank,
        )


class Llama31bEquivariantFlexibleConfig(ModelConfig):
    equivariant_layer_sizes: list[int]
    dense_classifier_sizes: list[int]
    target_modules: set[TargetModuleType]
    llm_layer_count: int

    def __init__(
        self,
        equivariant_layer_sizes: list[int],
        dense_classifier_sizes: list[int],
        equivariant_layers_activation: ActivationFunction,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
    ) -> None:
        self.equivariant_layer_sizes = equivariant_layer_sizes
        self.dense_classifier_sizes = dense_classifier_sizes
        self.equivariant_layers_activation = equivariant_layers_activation
        self.target_modules = target_modules
        self.llm_layer_count = llm_layer_count

    @property
    def name(self) -> str:
        return "equivariant_llama3_1b"

    def to_dict(self) -> dict:
        return {
            "equivariant_layer_sizes": [str(s) for s in self.equivariant_layer_sizes],
            "dense_classifier_sizes": [str(s) for s in self.dense_classifier_sizes],
            "llm_layer_count": self.llm_layer_count,
            "equivariant_layers_activation": str(self.equivariant_layers_activation),
            "target_modules": sorted([str(t) for t in self.target_modules]),
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return equivariant_classifiers.llama3_1b.Classifier(
            self.equivariant_layer_sizes,
            self.dense_classifier_sizes,
            self.target_modules,
            self.equivariant_layers_activation,
            self.llm_layer_count,
            device,
        )

    @classmethod
    def standard_sizes(
        cls,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
        equivariant_layers_activation: ActivationFunction,
    ) -> Llama31bEquivariantFlexibleConfig:
        return cls(
            equivariant_layer_sizes=[128],
            dense_classifier_sizes=[64],
            equivariant_layers_activation=equivariant_layers_activation,
            target_modules=target_modules,
            llm_layer_count=llm_layer_count,
        )


class Llama31bDeepFlexibleConfig(ModelConfig):
    dense_layer_sizes: list[int]
    head_layer_sizes: list[int]
    target_modules: set[TargetModuleType]
    llm_layer_count: int

    def __init__(
        self,
        dense_layer_sizes: list[int],
        head_layer_sizes: list[int],
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
    ) -> None:
        self.dense_layer_sizes = dense_layer_sizes
        self.head_layer_sizes = head_layer_sizes
        self.target_modules = target_modules
        self.llm_layer_count = llm_layer_count

    @property
    def name(self) -> str:
        return "deep_llama3_1b"

    def to_dict(self) -> dict:
        return {
            "dense_layer_sizes": [str(s) for s in self.dense_layer_sizes],
            "head_layer_sizes": [str(s) for s in self.head_layer_sizes],
            "llm_layer_count": self.llm_layer_count,
            "target_modules": sorted([str(t) for t in self.target_modules]),
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.llama3_1b.DeepClassifierLoraAB(
            self.dense_layer_sizes,
            self.head_layer_sizes,
            self.target_modules,
            self.llm_layer_count,
            device,
        )

    @classmethod
    def standard_sizes(
        cls,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
    ) -> Llama31bDeepFlexibleConfig:
        return cls(
            [24],
            [16],
            target_modules=target_modules,
            llm_layer_count=llm_layer_count,
        )


class Llama31bPeftGuardFlexibleConfig(ModelConfig):
    kernel_size: int
    out_channel: int
    convolution_output_size: int
    target_modules: set[TargetModuleType]
    llm_layer_count: int

    def __init__(
        self,
        kernel_size: int,
        out_channel: int,
        convolution_output_size: int,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
    ) -> None:
        self.kernel_size = kernel_size
        self.out_channel = out_channel
        self.convolution_output_size = convolution_output_size
        self.target_modules = target_modules
        self.llm_layer_count = llm_layer_count

    @property
    def name(self) -> str:
        return "peftguard_llama3_1b"

    def to_dict(self) -> dict:
        return {
            "kernel_size": str(self.kernel_size),
            "out_channel": str(self.out_channel),
            "convolution_output_size": str(self.convolution_output_size),
            "llm_layer_count": self.llm_layer_count,
            "target_modules": sorted([str(t) for t in self.target_modules]),
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return PEFTGuardLlama3(
            self.kernel_size,
            self.out_channel,
            self.convolution_output_size,
            self.target_modules,
            self.llm_layer_count,
            device,
        )

    @classmethod
    def standard_sizes(
        cls,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
    ) -> Self:
        return cls(
            kernel_size=8,
            out_channel=8,
            convolution_output_size=512,
            target_modules=target_modules,
            llm_layer_count=llm_layer_count,
        )


class LinearLlama31bLoraABOneLayerQueryAttentionConfig(ModelConfig):
    @property
    def name(self) -> str:
        return "linear_llama3_ab_1b_1_layer"

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.llama3_1b.LinearClassifierLoraABOneLayerOnlyQueryAttention(
            device,
        )


class LinearLlama31bLoraABConfig(ModelConfig):
    @property
    def name(self) -> str:
        return "linear_llama3_ab"

    target_modules: set[TargetModuleType]
    llm_layer_count: int

    def to_dict(self) -> dict:
        return {
            "llm_layer_count": self.llm_layer_count,
            "target_modules": sorted([str(t) for t in self.target_modules]),
            **super().to_dict(),
        }

    def __init__(
        self,
        target_modules: set[TargetModuleType],
        llm_layer_count: int,
    ) -> None:
        self.target_modules = target_modules
        self.llm_layer_count = llm_layer_count

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.llama3_1b.LinearClassifierLoraAB(
            self.target_modules,
            self.llm_layer_count,
            device,
        )


class LinearLlama31bOneLayerQueryAttentionConfig(ModelConfig):
    @property
    def name(self) -> str:
        return "linear_llama3_1b_1_layer"

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.llama3_1b.LinearClassifierOneLayerQueryAttention(
            device,
        )


class Llama31bLoraABOneLayerQueryAttentionConfig(ModelConfig):
    """Configuration for LLAMA3 1B dense model."""

    @property
    def name(self) -> str:
        return "dense_llama3_ab_1b_1_layer"

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.llama3_1b.DeepClassifierLoraABOneLayerOnlyQueryAttention(
            [24],
            [16],
            device,
        )


@dataclass
class DeepEncoderLoraABOneLayerConfig(ModelConfig):
    """Configuration for LLAMA3 1B dense model."""

    dense_layer_sizes: list[int]
    head_layer_sizes: list[int]
    ab_encoder_representation_size: int

    @classmethod
    def default(cls, ab_encoder_representation_size: int) -> Self:
        return cls(
            [128],
            [128],
            ab_encoder_representation_size,
        )

    @property
    def name(self) -> str:
        return "deep_encoder_dense_llama3_ab_1b_1_layer"

    def to_dict(self) -> dict:
        return {
            "dense_layer_sizes": self.dense_layer_sizes,
            "head_layer_sizes": self.head_layer_sizes,
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.encoder.DeepClassifierLoraABOneLayer(
            self.ab_encoder_representation_size,
            self.dense_layer_sizes,
            self.head_layer_sizes,
            device,
        )


@dataclass
class DeepEncoderConfig(ModelConfig):
    """Configuration for LLAMA3 1B dense model."""

    layer_sizes: list[int]
    encoder_representation_size: int

    @classmethod
    def default(cls, encoder_representation_size: int) -> Self:
        return cls(
            [128, 64],
            encoder_representation_size,
        )

    @property
    def name(self) -> str:
        return "deep_encoder_dense_llama3_ab_1b_1_layer"

    def to_dict(self) -> dict:
        return {
            "layer_sizes": self.layer_sizes,
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.encoder.DeepClassifier(
            self.encoder_representation_size,
            self.layer_sizes,
            device,
        )


@dataclass
class LinearEncoderOneLayerConfig(ModelConfig):
    """Configuration for LLAMA3 1B dense model."""

    encoder_representation_size: int

    @property
    def name(self) -> str:
        return "linear_encoder_dense_llama3_ab_1b_1_layer"

    def to_dict(self) -> dict:
        return {
            **super().to_dict(),
        }

    def create_model(self, device: str) -> torch.nn.Module:
        return standard_classifiers.encoder.LinearClassifier(
            self.encoder_representation_size,
            device,
        )


def count_total_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
