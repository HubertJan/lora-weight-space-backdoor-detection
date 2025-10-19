import torch
from torch.utils.data import Dataset, random_split


def split_dataset_into_train_val_test(
    dataset: Dataset,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
    test_frac: float = 0.15,
    rng: torch.Generator | None = None,
) -> tuple[Dataset, Dataset, Dataset]:
    assert abs(train_frac + val_frac + test_frac - 1.0) < 1e-6, (
        "Fractions must sum to 1."
    )

    n_total = len(dataset)
    n_train = int(n_total * train_frac)
    n_val = int(n_total * val_frac)
    n_test = n_total - n_train - n_val  # Ensure total matches

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [n_train, n_val, n_test],
        generator=rng,
    )

    return train_dataset, val_dataset, test_dataset
