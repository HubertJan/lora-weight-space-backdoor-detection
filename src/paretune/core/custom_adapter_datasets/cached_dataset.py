from collections import OrderedDict
from typing import Any

from torch.utils.data import Dataset


class LRUCache(OrderedDict):
    def __init__(self, maxsize: int = 1024) -> None:
        super().__init__()
        self.maxsize = maxsize

    def get(self, k: Any) -> Any:  # type: ignore
        v = super().get(k)
        if v is not None:
            self.move_to_end(k)
        return v

    def put(self, k: Any, v: Any):
        self[k] = v
        self.move_to_end(k)
        if len(self) > self.maxsize:
            self.popitem(last=False)


class CachedDataset(Dataset):
    def __init__(self, base_ds: Dataset, max_cache: int = 8192) -> None:
        self.ds = base_ds
        self._cache = LRUCache(maxsize=max_cache)

    def __len__(self) -> int:
        method = getattr(self.ds, "__len__", None)
        if callable(method):
            return self.ds.__len__()  # type: ignore  # noqa: PGH003
        raise NotImplementedError

    def __getitem__(self, idx: Any) -> Any:
        v = self._cache.get(idx)
        if v is None:
            v = self.ds[idx]
            self._cache.put(idx, v)
        return v
