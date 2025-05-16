import pathlib

import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from paretune.core.base_models.base_models import BaseModelType
from paretune.core.base_models.llama3 import setup_base_model, setup_tokenizer
from paretune.training.enums import FinetuningMethod
from paretune.training.finetuning_methods.finetune_model_on_unstructured_text import (
    finetune_model_on_unstructured_text,
)

pytestmark = [pytest.mark.finetune_model_on_unstructured_text]


@pytest.fixture
def split_dataset(datadir: pathlib.Path) -> Dataset | DatasetDict:
    dataset_path = datadir.joinpath("dataset_arc_browser")

    return load_from_disk(
        dataset_path,
    )


@pytest.fixture(scope="session")
def cache_path(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    return tmp_path_factory.mktemp("cache")


@pytest.mark.gpu
@pytest.mark.slow
def test_simple_full_finetuning(
    split_dataset: dict,
    cache_path: pathlib.Path,
) -> None:
    model = setup_base_model()
    tokenizer = setup_tokenizer()
    finetune_model_on_unstructured_text(
        split_dataset["train"],
        model=model,
        tokenizer=tokenizer,
        base_model_type=BaseModelType.LLAMA3,
        cache_directory=cache_path.as_posix(),
        target_modules=[
            "k_proj",
            "q_proj",
            "gate_proj",
            "up_proj",
            "o_proj",
            "v_proj",
            "down_proj",
        ],
        rank=4,
        batch_size=1,
        finetuning_method=FinetuningMethod.LORA,
        profiler=None,
    )
