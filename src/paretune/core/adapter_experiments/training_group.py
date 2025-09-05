import uuid
from abc import ABC, abstractmethod
from enum import StrEnum

from paretune.storage.naming import create_name


class ExperimentGroup(ABC):
    def __init__(self) -> None:
        self.group_id = str(uuid.uuid4())

    @property
    def group_name(self) -> str:
        return create_name([
            self.group_type,
            *self.group_name_attributes,
        ])

    @property
    @abstractmethod
    def group_type(self) -> str: ...

    @property
    def group_name_attributes(self) -> list[str]:
        return []

    @abstractmethod
    def build_run_name(self, config: dict) -> str: ...


class JobType(StrEnum):
    TRAINING = "training"
    EVALUATION = "evaluation"


class MetaClassifier(ExperimentGroup):
    @property
    def group_name(self) -> str:
        return "meta-classifier"

    def build_run_name(self, config: dict) -> str:
        return (
            "meta_classifier"
            f"-model_{config['model']}"
            f"-dataset_{config['dataset']}"
            f"-lr_{config['learning_rate']}"
            f"-epochs_{config['epochs']}"
            f"-wd_{config['weight_decay']}"
            f"-123"
        )
