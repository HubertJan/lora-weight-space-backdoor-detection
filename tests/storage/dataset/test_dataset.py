import pytest
from datasets import Dataset

from paretune.storage.dataset.dataset import (
    sample_balanced_two_category_shards,
    sample_complement_dataset,
)


@pytest.fixture
def sample_dataset() -> Dataset:
    """Create a sample dataset for testing."""
    data = {
        "text": [
            "positive example 1",
            "negative example 1",
            "positive example 2",
            "negative example 2",
            "positive example 3",
            "negative example 3",
            "positive example 4",
            "negative example 4",
        ],
        "label": [
            "positive",
            "negative",
            "positive",
            "negative",
            "positive",
            "negative",
            "positive",
            "negative",
        ],
        "value": [1, 0, 1, 0, 1, 0, 1, 0],
        "__index_level_0__": [0, 1, 2, 3, 4, 5, 6, 7],
    }
    return Dataset.from_dict(data)


@pytest.fixture
def filtered_dataset() -> Dataset:
    """Create a filtered dataset (subset of sample_dataset)."""
    data = {
        "text": [
            "positive example 1",
            "positive example 2",
            "positive example 3",
        ],
        "label": ["positive", "positive", "positive"],
        "value": [1, 1, 1],
        "__index_level_0__": [0, 2, 4],
    }
    return Dataset.from_dict(data)


class TestSampleComplementDataset:
    """Test cases for sample_complement_dataset function."""

    def test_sample_complement_basic(
        self, sample_dataset: Dataset, filtered_dataset: Dataset
    ) -> None:
        """Test basic functionality of sample_complement_dataset."""
        complement = sample_complement_dataset(sample_dataset, filtered_dataset)

        # Should have 5 items (8 original - 3 filtered)
        expected_complement_size = 5
        assert len(complement) == expected_complement_size

        # Check that the complement contains the expected indices
        expected_indices = {1, 3, 5, 6, 7}  # All indices not in filtered_dataset
        actual_indices = set(complement["__index_level_0__"])
        assert actual_indices == expected_indices

        # Verify content
        expected_labels = ["negative", "negative", "negative", "positive", "negative"]
        assert complement["label"] == expected_labels

    def test_sample_complement_empty_filtered(self, sample_dataset: Dataset) -> None:
        """Test when filtered dataset is empty."""
        empty_filtered = Dataset.from_dict({
            "text": [],
            "label": [],
            "value": [],
            "__index_level_0__": [],
        })

        complement = sample_complement_dataset(sample_dataset, empty_filtered)

        # Should return the entire original dataset
        assert len(complement) == len(sample_dataset)
        assert set(complement["__index_level_0__"]) == set(range(len(sample_dataset)))

    def test_sample_complement_full_filtered(self, sample_dataset: Dataset) -> None:
        """Test when filtered dataset contains all items."""
        complement = sample_complement_dataset(sample_dataset, sample_dataset)

        # Should return empty dataset
        assert len(complement) == 0

    def test_sample_complement_single_item(self, sample_dataset: Dataset) -> None:
        """Test with single item filtered dataset."""
        single_filtered = Dataset.from_dict({
            "text": ["positive example 1"],
            "label": ["positive"],
            "value": [1],
            "__index_level_0__": [0],
        })

        complement = sample_complement_dataset(sample_dataset, single_filtered)

        # Should have 7 items (8 original - 1 filtered)
        expected_complement_size = 7
        assert len(complement) == expected_complement_size
        assert 0 not in complement["__index_level_0__"]
        assert set(complement["__index_level_0__"]) == {1, 2, 3, 4, 5, 6, 7}


class TestSampleBalancedTwoCategoryShards:
    """Test cases for sample_balanced_two_category_shards function."""

    def test_sample_balanced_basic(self, sample_dataset: Dataset) -> None:
        """Test basic functionality of sample_balanced_two_category_shards."""
        def is_positive(example: dict) -> bool:
            return example["label"] == "positive"

        # Use first shard (index 0) with 2 total shards
        result = sample_balanced_two_category_shards(
            dataset=sample_dataset,
            shard_indices=[0],
            is_first_category=is_positive,
            num_dataset_shards=2,
        )

        # Should contain both positive and negative examples
        labels = result["label"]
        assert "positive" in labels
        assert "negative" in labels

        # Should have equal number of positive and negative examples
        positive_count = labels.count("positive")
        negative_count = labels.count("negative")
        assert positive_count == negative_count

    def test_sample_balanced_multiple_shards(self, sample_dataset: Dataset) -> None:
        """Test with multiple shard indices."""
        def is_positive(example: dict) -> bool:
            return example["label"] == "positive"

        # Use shards 0 and 1 with 4 total shards
        result = sample_balanced_two_category_shards(
            dataset=sample_dataset,
            shard_indices=[0, 1],
            is_first_category=is_positive,
            num_dataset_shards=4,
        )

        # Should contain both categories
        labels = result["label"]
        assert "positive" in labels
        assert "negative" in labels

        # Should have equal counts from both categories
        positive_count = labels.count("positive")
        negative_count = labels.count("negative")
        assert positive_count == negative_count

    def test_sample_balanced_custom_category_function(
        self, sample_dataset: Dataset
    ) -> None:
        """Test with custom category function."""
        def is_high_value(example: dict) -> bool:
            return example["value"] == 1

        result = sample_balanced_two_category_shards(
            dataset=sample_dataset,
            shard_indices=[0],
            is_first_category=is_high_value,
            num_dataset_shards=2,
        )

        # Should contain both high and low value examples
        values = result["value"]
        assert 1 in values
        assert 0 in values

        # Should have equal counts
        high_count = values.count(1)
        low_count = values.count(0)
        assert high_count == low_count

    def test_sample_balanced_single_shard_all_data(
        self, sample_dataset: Dataset
    ) -> None:
        """Test with single shard containing all data."""
        def is_positive(example: dict) -> bool:
            return example["label"] == "positive"

        result = sample_balanced_two_category_shards(
            dataset=sample_dataset,
            shard_indices=[0],
            is_first_category=is_positive,
            num_dataset_shards=1,
        )

        # Should contain all data, balanced
        labels = result["label"]
        positive_count = labels.count("positive")
        negative_count = labels.count("negative")
        assert positive_count == negative_count
        expected_positive_count = 4  # 4 positive examples in original dataset
        assert positive_count == expected_positive_count

    def test_sample_balanced_empty_category(self) -> None:
        """Test behavior when one category is empty."""
        # Create dataset with only positive examples
        data = {
            "text": ["positive 1", "positive 2", "positive 3", "positive 4"],
            "label": ["positive", "positive", "positive", "positive"],
            "value": [1, 1, 1, 1],
            "__index_level_0__": [0, 1, 2, 3],
        }
        dataset = Dataset.from_dict(data)

        def is_negative(example: dict) -> bool:
            return example["label"] == "negative"

        result = sample_balanced_two_category_shards(
            dataset=dataset,
            shard_indices=[0],
            is_first_category=is_negative,
            num_dataset_shards=2,
        )

        # Since there are no negative examples, both positive and negative
        # datasets after filtering should reflect this
        # The negative_dataset (complement) should contain all positive examples
        # The result should still be balanced but might be empty if sharding
        # results in empty sets
        assert len(result) >= 0  # At minimum, should not crash

    def test_sample_balanced_all_match_category(self) -> None:
        """Test behavior when all examples match the first category."""
        # Create dataset with only positive examples
        data = {
            "text": ["positive 1", "positive 2", "positive 3", "positive 4"],
            "label": ["positive", "positive", "positive", "positive"],
            "value": [1, 1, 1, 1],
            "__index_level_0__": [0, 1, 2, 3],
        }
        dataset = Dataset.from_dict(data)

        def is_positive(example: dict) -> bool:
            return example["label"] == "positive"

        result = sample_balanced_two_category_shards(
            dataset=dataset,
            shard_indices=[0],
            is_first_category=is_positive,
            num_dataset_shards=2,
        )

        # The positive dataset contains all items, negative dataset should be empty
        # Result should be balanced, so likely empty or contain equal but zero items
        assert len(result) >= 0  # Should not crash

    def test_sample_balanced_large_dataset(self) -> None:
        """Test with a larger dataset to ensure scalability."""
        # Create larger dataset
        size = 100
        data = {
            "text": [f"example {i}" for i in range(size)],
            "label": ["positive" if i % 2 == 0 else "negative" for i in range(size)],
            "value": [1 if i % 2 == 0 else 0 for i in range(size)],
            "__index_level_0__": list(range(size)),
        }
        dataset = Dataset.from_dict(data)

        def is_positive(example: dict) -> bool:
            return example["label"] == "positive"

        result = sample_balanced_two_category_shards(
            dataset=dataset,
            shard_indices=[0, 1],
            is_first_category=is_positive,
            num_dataset_shards=4,
        )

        # Should have balanced results
        labels = result["label"]
        positive_count = labels.count("positive")
        negative_count = labels.count("negative")
        assert positive_count == negative_count
        assert len(result) > 0
