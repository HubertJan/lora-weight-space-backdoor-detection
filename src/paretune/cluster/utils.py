import random
import time
from collections.abc import Callable

import submitit


def execute_or_schedule(
    func: Callable,
    jobs: list[submitit.Job],
    executor: submitit.Executor | None = None,
) -> None:
    if executor:
        jobs.append(executor.submit(func))
    else:
        func()


def add_random_sleep(func, *args, **kwargs):
    sleep_time = random.uniform(0, 60)  # noqa: S311
    print(f"Sleeping for {sleep_time:.2f}s before starting job")
    time.sleep(sleep_time)
    return func(*args, **kwargs)
