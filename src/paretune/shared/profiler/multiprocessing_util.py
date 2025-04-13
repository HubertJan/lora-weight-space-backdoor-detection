import os
import warnings
from abc import ABC
from itertools import zip_longest
from multiprocessing import Queue


class ResultHandler(ABC):
    """ResultHandler for Multiprocessing Results.
    Works like a Queue but can be implemented in different ways.
    """

    def __init__(self):
        self.column_names: tuple[str, ...] = ()
        self.dtypes: tuple[type, ...] = ()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def set_columns(self, names: tuple[str, ...], dtypes: tuple[type, ...] = None):
        assert len(names) == len(dtypes), "Length of names and dtypes must be equal"
        self.column_names = names
        self.dtypes = dtypes

    def put(self, data: tuple[any, ...]):
        raise NotImplementedError

    def get(self) -> tuple[any, ...] | None:
        raise NotImplementedError

    def get_all(self) -> list[tuple[any, ...]]:
        raise NotImplementedError


class MPQueueResultHandler(ResultHandler):
    """Multiprocessing Queue ResultHandler.
    Wrapper for a multiprocessing.Queue
    """

    def __init__(self):
        super().__init__()
        self.queue = Queue()

    def put(self, data):
        return self.queue.put(data)

    def get(self) -> tuple[any, ...] | None:
        return self.queue.get()

    def get_all(self) -> list[tuple[any, ...]]:
        data = []
        for el in iter(self.queue.get, None):
            data.append(el)
        return data


class FileCacheResultHandler(ResultHandler):
    """File Cache ResultHandler.
    Writes data to a file and reads it from a file on disk.

    Args:
        file_path (str): path to the file
        force (bool): if True the file will be overwritten if it already exists

    """

    def __init__(self, file_path: str, force: bool = False):
        super().__init__()
        self.file_path = file_path
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        if force and os.path.isfile(file_path):
            os.remove(file_path)
        if os.path.isfile(file_path) and os.path.getsize(file_path) > 0:
            warnings.warn(f"Warning: File {file_path} already exists and is not empty")

        self.file_obj = None

    def __enter__(self):
        self.file_obj = open(self.file_path, "a", encoding="utf-8")
        return self

    def __exit__(self, *args):
        self.file_obj.close()

    def set_columns(self, header: tuple[str, ...], dtypes: tuple[type, ...] = None):
        super().set_columns(header, dtypes)
        if os.path.exists(self.file_path) and os.path.getsize(self.file_path) > 0:
            return
        with open(self.file_path, "w", encoding="utf-8") as file_obj:
            file_obj.write(",".join(header) + "\n")

    def put(self, data):
        if not isinstance(data, tuple):
            return
        self.file_obj.write(",".join([str(el) for el in data]) + "\n")

    def _read_line_tuple(self, line: str) -> tuple[any, ...]:
        return tuple(
            t(el)
            for el, t in zip_longest(
                line.strip().split(","),
                self.dtypes,
                fillvalue=str,
            )
        )

    def get(self) -> tuple[any, ...] | None:
        with open(self.file_path, encoding="utf-8") as file_obj:
            lines = file_obj.readlines()[1 if len(self.column_names) > 0 else 0 :]
            if not lines:
                return None
            return self._read_line_tuple(lines[-1])

    def get_all(self) -> list[tuple[any, ...]]:
        with open(self.file_path, encoding="utf-8") as file_obj:
            lines = file_obj.readlines()[1 if len(self.column_names) > 0 else 0 :]
            data = [self._read_line_tuple(line) for line in lines]
        return data
