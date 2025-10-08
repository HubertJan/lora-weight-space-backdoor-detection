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
