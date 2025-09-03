import pytest

from experiments.train_meta_classifier.gl.gl_adapter_dataset import (
    GLToxicLoraAdapterDataset,
)
from experiments.train_meta_classifier.gl.gl_operations import (
    InvertableMatrix,
    is_close_enough,
)
from paretune.applications.adapter_checkpoints.adapter_checkpoints import (
    load_all_imdb_adapter_pool_v3_samples,
)
from paretune.core.adapter_experiments.adapter_datasets.weight_name_utils import (
    LoraType,
)
from paretune.core.custom_adapter_datasets.datasets import ToxicLoraAdapterDataset
from paretune.core.meta_classifiers.llama3_1b_stats import Llama3Layer


@pytest.mark.parametrize(
    "matrix_type",
    [
        (InvertableMatrix.GENERAL),
        (InvertableMatrix.ORTHOGONAL),
        (InvertableMatrix.PERMUTATION),
        (InvertableMatrix.SCALING),
    ],
)
def test_equivalance(matrix_type: InvertableMatrix) -> None:
    samples = load_all_imdb_adapter_pool_v3_samples()

    gl_dataset = GLToxicLoraAdapterDataset(
        samples,
        matrix_type,
        [10],
        only_attention=True,
    )

    default_dataset = ToxicLoraAdapterDataset(
        samples,
        [10],
        only_attention=True,
    )

    for original, gl in zip(default_dataset, gl_dataset, strict=False):  # type: ignore  # noqa: PGH003
        original_a = original[0][Llama3Layer.QUERY_ATTENTION][LoraType.A]
        original_b = original[0][Llama3Layer.QUERY_ATTENTION][LoraType.B]
        original_full = original_b @ original_a
        gl_a = gl[0][Llama3Layer.QUERY_ATTENTION][LoraType.A]
        gl_b = gl[0][Llama3Layer.QUERY_ATTENTION][LoraType.B]
        gl_full = gl_b @ gl_a
        assert is_close_enough(original_full, gl_full)
    print("All close enough")
