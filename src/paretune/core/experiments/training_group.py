from abc import ABC, abstractmethod


class ExperimentGroup(ABC):
    @property
    @abstractmethod
    def group_name(self) -> str: ...

    @abstractmethod
    def build_run_name(self, config: dict) -> str: ...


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
