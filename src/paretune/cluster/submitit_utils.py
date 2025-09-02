import sys
from pathlib import Path

import submitit

SLURM_ACCOUNT = "sci-herbrich"
SLURM_GPU_PARTITION = "gpu"
SLURM_AISC_PARTITION = "aisc"
SLURM_CPU_PARTITION = "cpu"
SUBMITIT_SLURM_SETUP_KEY = "setup"


def ensure_setup_command_exists(executor: submitit.Executor, command: str) -> None:
    if SUBMITIT_SLURM_SETUP_KEY not in executor.parameters:
        executor.update_parameters(slurm_setup=[command])
        return
    if command not in executor.parameters[SUBMITIT_SLURM_SETUP_KEY]:
        executor.parameters[SUBMITIT_SLURM_SETUP_KEY].append(
            command,
        )


def add_slurm_setup_command(executor: submitit.Executor, command: str) -> None:
    if SUBMITIT_SLURM_SETUP_KEY not in executor.parameters:
        executor.update_parameters(slurm_setup=[command])
        return

    executor.parameters[SUBMITIT_SLURM_SETUP_KEY].append(
        command,
    )


def warn_if_wrong_executable(expected_executable: str) -> None:
    if expected_executable in sys.executable:
        return

    truncation_depth = 3

    path_parts = Path(sys.executable).parts
    last_three = (
        "/".join(path_parts[-3:-2])
        if len(path_parts) >= truncation_depth
        else str(Path(sys.executable))
    )
    truncated_path = (
        f"{last_three}" if len(path_parts) > truncation_depth else last_three
    )

    print(  # noqa: T201
        f"WARN: Current environemnt is {truncated_path}"
        f" but expected {expected_executable}",
    )
