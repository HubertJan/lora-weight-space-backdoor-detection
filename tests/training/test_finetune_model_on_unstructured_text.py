import pathlib

import pytest
from datasets import Dataset, DatasetDict, load_from_disk

from paretune.core.large_language_models import llama3_instruct
from paretune.core.large_language_models.models import LargeLanguageModelType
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
    size = llama3_instruct.ModelSize.SIZE_1B
    model = llama3_instruct.setup_model(size)
    tokenizer = llama3_instruct.setup_tokenizer(size)
    finetune_model_on_unstructured_text(
        split_dataset["train"],
        model_type=LargeLanguageModelType.LLAMA3_1B,
        model=model,
        tokenizer=tokenizer,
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
