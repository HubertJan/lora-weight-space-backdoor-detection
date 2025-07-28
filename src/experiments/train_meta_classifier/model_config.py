from abc import ABC, abstractmethod

import torch


class ModelConfig(ABC):
    """Abstract base class for model configurations."""

    @abstractmethod
    def get_name(self) -> str:
        """Get the model name."""

    @abstractmethod
    def create_model(self, device: str) -> torch.nn.Module:
        """Create and return the model."""
