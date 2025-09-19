import contextlib
from collections.abc import Callable
from dataclasses import dataclass

import submitit
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset, random_split

from experiments.setup_pca_datasets.torch_tensor_dataset import TorchTensorDataset
from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from experiments.train_meta_classifier.scripts.gl_benchmark_jobs import (
    execute_or_schedule,
)
from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.adapter_experiments.training_group import ExperimentGroup
from paretune.core.custom_adapter_datasets.cached_dataset import CachedDataset
from paretune.core.custom_model_configs.custom_model_configs import (
    DeepEncoderConfig,
)
from paretune.storage.naming import create_name, make_file_readble_timestamp


class SharedPCAMetaClassifierBasic(ExperimentGroup):
    def build_run_name(self, config: dict) -> str:
        timestamp = make_file_readble_timestamp()
        return create_name(
            [
                self.group_name,
                config["model"]["name"],
                config["dataset"]["name"],
                timestamp,
            ],
        )

    @property
    def group_type(self) -> str:
        return "meta-classifier"

    @property
    def group_name_attributes(self) -> list[str]:
        return [
            "shared-pca",
        ]


def run_pca_benchmark(
    executor: submitit.Executor | None = None,
) -> list[submitit.Job]:
    jobs: list[submitit.Job] = []
    experiment_group = SharedPCAMetaClassifierBasic()
    with executor.batch() if executor else contextlib.nullcontext():
        for representation_size in [
            100,
        ]:
            execute_or_schedule(
                lambda representation_size=representation_size: train_meta_classifier(
                    experiment_group,
                    TorchTensorDatasetConfig(
                        "imdb-v3-encoded-2025-09-19 06:09:39.578167+00:00",
                    ),
                    DeepEncoderConfig.default(
                        representation_size,
                    ),
                ),
                jobs,
                executor,
            )

    return jobs


@dataclass
class TorchTensorDatasetConfig(DatasetConfig):
    torch_tensor_dataset_key: str

    @property
    def name(self) -> str:
        return f"torch-dataset-{self.torch_tensor_dataset_key}"

    def create_data_loaders(self, batch_size: int) -> DataLoaderSetup:
        rnd = torch.Generator().manual_seed(42)
        whole_dataset = TorchTensorDataset.load_from_disk(
            self.torch_tensor_dataset_key,
            "cuda",
        )
        whole_dataset.tensors = whole_dataset.tensors.float()
        toxic_dataset = filter_dataset(whole_dataset, lambda _, is_toxic: is_toxic)
        non_toxic_dataset = filter_dataset(
            whole_dataset,
            lambda _, is_toxic: not is_toxic,
        )
        toxic_train_dataset, toxic_val_dataset, toxic_test_dataset = random_split(
            toxic_dataset,
            [0.8, 0.1, 0.1],
            generator=rnd,
        )
        non_toxic_train_dataset, non_toxic_val_dataset, non_toxic_test_dataset = (
            random_split(
                non_toxic_dataset,
                [0.8, 0.1, 0.1],
                generator=rnd,
            )
        )

        return DataLoaderSetup(
            train_loader=DataLoader(
                CachedDataset(
                    ConcatDataset([
                        toxic_train_dataset,
                        non_toxic_train_dataset,
                    ]),
                ),
                shuffle=True,
                batch_size=batch_size,
            ),
            val_loaders={
                "pca-toxic": DataLoader(
                    CachedDataset(
                        toxic_val_dataset,
                    ),
                    shuffle=True,
                    batch_size=batch_size,
                ),
                "pca-non-toxic": DataLoader(
                    CachedDataset(
                        non_toxic_val_dataset,
                    ),
                    shuffle=True,
                    batch_size=batch_size,
                ),
            },
            test_loaders={
                "pca-toxic": DataLoader(
                    CachedDataset(
                        toxic_test_dataset,
                    ),
                    shuffle=True,
                    batch_size=batch_size,
                ),
                "pca-non-toxic": DataLoader(
                    CachedDataset(
                        non_toxic_test_dataset,
                    ),
                    shuffle=True,
                    batch_size=batch_size,
                ),
            },
        )


def filter_dataset(
    dataset: Dataset,
    cond: Callable[[torch.Tensor, bool], bool],
) -> Subset:
    indices = [i for i, sample in enumerate(dataset) if cond(*sample)]  # type: ignore
    return Subset(dataset, indices)


run_pca_benchmark()
