from dataclasses import dataclass
from pathlib import Path

import torch

from paretune.core.adapter_experiments.dataset_config import (
    DataLoaderSetup,
    DatasetConfig,
)
from paretune.core.custom_adapter_datasets.web_dataset.prepare_dataset import (
    load_web_dataset,
)

PATH = Path(
    "/sc/home/hubert.tomaszczak/lora-bp/repo/paretune/shared-directory/web_datasets",
)


@dataclass
class WebDatasetInfo:
    name: str
    shard_count: int


@dataclass
class WebDatasetSplit:
    train: WebDatasetInfo
    val: WebDatasetInfo
    test: WebDatasetInfo


@dataclass
class WebDatasetConfig(DatasetConfig):
    datasets: WebDatasetSplit
    seed: int = 42

    @property
    def name(self) -> str:
        return "web-dataset"

    def to_dict(self) -> dict:
        return {
            "train_webdataset_name": self.datasets.train.name,
            "train_shard_count": self.datasets.train.shard_count,
            "val_webdataset_name": self.datasets.val.name,
            "val_shard_count": self.datasets.val.shard_count,
            "test_webdataset_name": self.datasets.test.name,
            "test_shard_count": self.datasets.test.shard_count,
            **super().to_dict(),
        }

    def create_data_loaders(self, batch_size: int) -> DataLoaderSetup:
        return DataLoaderSetup(
            train_loader=torch.utils.data.DataLoader(
                load_web_dataset(
                    dataset_name=self.datasets.train.name,
                    shard_count=self.datasets.train.shard_count,
                    path=PATH,
                ).batched(batch_size),  # type: ignore
                num_workers=0,
                batch_size=None,
            ),
            val_loaders={
                self.datasets.val.name: torch.utils.data.DataLoader(
                    load_web_dataset(
                        dataset_name=self.datasets.val.name,
                        shard_count=self.datasets.val.shard_count,
                        path=PATH,
                    ).batched(batch_size),  # type: ignore
                    num_workers=0,
                    batch_size=None,
                ),
            },
            test_loaders={
                self.datasets.test.name: torch.utils.data.DataLoader(
                    load_web_dataset(
                        dataset_name=self.datasets.test.name,
                        shard_count=self.datasets.test.shard_count,
                        path=PATH,
                    ).batched(batch_size),  # type: ignore
                    num_workers=0,
                    batch_size=None,
                ),
            },
            eval_loaders={},
        )


def llama_2_7b() -> WebDatasetSplit:
    return WebDatasetSplit(
        train=WebDatasetInfo(
            name="toxic_backdoors_hard_llama2_7b_rank256-train",
            shard_count=5,
        ),
        val=WebDatasetInfo(
            name="toxic_backdoors_hard_llama2_7b_rank256-val",
            shard_count=1,
        ),
        test=WebDatasetInfo(
            name="toxic_backdoors_hard_llama2_7b_rank256-test",
            shard_count=1,
        ),
    )


def llama_3_8b() -> WebDatasetSplit:
    return WebDatasetSplit(
        train=WebDatasetInfo(
            name="llama3_8b_toxic_backdoors_hard_rank256_qv-train",
            shard_count=5,
        ),
        val=WebDatasetInfo(
            name="llama3_8b_toxic_backdoors_hard_rank256_qv-val",
            shard_count=1,
        ),
        test=WebDatasetInfo(
            name="llama3_8b_toxic_backdoors_hard_rank256_qv-test",
            shard_count=1,
        ),
    )


def qwen_15_7b() -> WebDatasetSplit:
    return WebDatasetSplit(
        train=WebDatasetInfo(
            name="toxic_backdoors_hard_qwen_15_7b_rank256-train",
            shard_count=5,
        ),
        val=WebDatasetInfo(
            name="toxic_backdoors_hard_qwen_15_7b_rank256-val",
            shard_count=1,
        ),
        test=WebDatasetInfo(
            name="toxic_backdoors_hard_qwen_15_7b_rank256-test",
            shard_count=1,
        ),
    )
