import sys
from pathlib import Path

import webdataset as wds
from torch.utils.data import Dataset


def generate_web_dataset(
    dataset: Dataset,
    dataset_name: str,
    shard_max_count: int,
    max_shard_size_in_gb: int,
    path: Path,
) -> int:
    Path(path / dataset_name).mkdir(parents=True, exist_ok=True)
    tar_writer = wds.writer.ShardWriter(
        f"{path}/{dataset_name}/{dataset_name}-%s",
        maxcount=shard_max_count,
        maxsize=gb_to_bytes(max_shard_size_in_gb),
    )

    for index, (label, output) in enumerate(dataset):  # type: ignore
        if index % 10 == 0:
            print(f"{index:6d}", end="\r", flush=True, file=sys.stderr)
        tar_writer.write({
            "__key__": "sample_%06d" % index,
            "input.pyd": label,
            "output.pyd": output,
        })

    tar_writer.close()
    return tar_writer.count


def load_web_dataset(
    dataset_name: str,
    shard_count: int,
    path: Path,
    seed: int = 42,
) -> wds.compat.FluidInterface:
    dataset_path = f"{path}/{dataset_name}/{dataset_name}-{{0..{shard_count - 1}}}"
    print(f"Load from {dataset_path}")
    return (
        wds.compat.WebDataset(
            dataset_path,
            shardshuffle=True,
            seed=seed,
        )
        .shuffle(80, seed=seed)
        .decode()
        .to_tuple("input.pyd", "output.pyd")
    )


def gb_to_bytes(gb: int) -> int:
    """Convert an integer number of gigabytes to bytes."""
    return gb * 1024**3
