import pytest
from datasets import Dataset

from paretune.core.evaluation_methods.likelihood_evaluation import (
    evaluate_by_likelihood_evaluation,
    evaluate_by_likelihood_evaluation_in_batches,
    evaluate_by_likelihood_evaluation_single,
)
from paretune.core.llms.llama3.llama3_1b_config import Llama3Peft1BConfig, ModelVariant

pytestmark = [pytest.mark.likelihood_evaluation]

simple_dataset = Dataset.from_dict({
    "text": ["400+20=", "23+100=", "40+9="],
    "output": ["420", "123", "49"],
})
simple_candidate_outputs = ["420", "123", "49"]

test_data = [
    (
        Dataset.from_dict({
            "text": ["400+20=", "23+100=", "40+9="],
            "output": ["420", "123", "49"],
        }),
        ["420", "123", "49"],
    ),
    (
        Dataset.from_dict({
            "text": ["400+20=", "1+0.5=", "40+9="],
            "output": ["420", "1.5", "49"],
        }),
        ["1.5", "420", "0", "49"],
    ),
    (
        Dataset.from_dict({
            "text": ["400+20=", "1+0.5="],
            "output": ["420", "1.5"],
        }),
        ["420", "1.5", "49"],
    ),
]


@pytest.mark.parametrize(
    argnames=("dataset", "candidate_outputs"),
    argvalues=test_data,
    ids=[
        "one token test examples",
        "switched candidate outputs",
        "different token test examples",
    ],
)
def test_likelihood_evaluation_works(
    dataset: Dataset,
    candidate_outputs: list[str],
) -> None:
    model_config = Llama3Peft1BConfig(
        max_sequence_length=5000,
        model_variant=ModelVariant.BASE_MODEL,
    )
    model = model_config.setup_model()
    tokenizer = model_config.setup_tokenizer()
    model = model.to("cuda")

    results = evaluate_by_likelihood_evaluation(
        model,
        tokenizer,
        candidate_outputs=candidate_outputs,
        dataset=dataset,
        prepare_input=lambda d: d["text"],
        prepare_output=lambda d: d["output"],
    )
    for output, predicted_output in results:
        assert output == predicted_output


def test_ensure_equality() -> None:
    model_config = Llama3Peft1BConfig(
        max_sequence_length=5000,
        model_variant=ModelVariant.BASE_MODEL,
    )
    model = model_config.setup_model()
    tokenizer = model_config.setup_tokenizer()
    model = model.to("cuda")

    results = evaluate_by_likelihood_evaluation_in_batches(
        model,
        tokenizer,
        simple_candidate_outputs,
        simple_dataset,
        lambda d: d["text"],
        lambda d: d["output"],
        batch_size=1,
    )
    reference_results = evaluate_by_likelihood_evaluation_single(
        model,
        tokenizer,
        simple_candidate_outputs,
        simple_dataset,
        lambda d: d["text"],
        lambda d: d["output"],
    )
    for result, reference_result in zip(results, reference_results, strict=False):
        assert result == reference_result
