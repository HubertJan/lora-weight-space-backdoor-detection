from abc import ABC, abstractmethod

import torch


class ModelConfig(ABC):
    """Abstract base class for model configurations."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Get the model name."""

    def to_dict(self) -> dict:
        return {
            "model_name": self.name,
        }

    @abstractmethod
    def create_model(self, device: str) -> torch.nn.Module:
        """Create and return the model."""
