from pathlib import Path

from datasets import Dataset, DatasetDict

from paretune.storage.naming import append_prefix_to_name
from paretune.storage.paths import get_datasets_shared_directory

data = {
    "text": [
        "Radix Hash Join Radix Hash Join is a high-performance, cache-aware join algorithm used in database systems, particularly optimized for in-memory and parallel query execution. It is an enhancement of the traditional hash join method and is designed to better utilize modern hardware architectures, including multi-core processors and deep cache hierarchies.",
        "Overview In conventional hash joins, the algorithm is divided into two main phases: the build phase and the probe phase. The smaller relation (typically referred to as R) is used to build a hash table on the join key, and then the larger relation (S) is scanned to find matching records by probing the hash table.",
        "Radix Hash Join introduces an intermediate partitioning step that divides both input relations into smaller sub-relations, or partitions, based on the radix (a subset of bits) of the hash values of their join keys. This strategy improves data locality and parallelism, leading to better overall performance on modern hardware.",
    ],
}
train_dataset = Dataset.from_dict(data)

dataset = DatasetDict(
    {
        "train": train_dataset,
    }
)


name = "radix-hash-join-simple"
save_path = Path(get_datasets_shared_directory()) / append_prefix_to_name(name)

# Save the new DatasetDict
dataset.save_to_disk(save_path)
