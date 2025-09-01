import sys
from pathlib import Path

import submitit

from paretune.storage.paths import (
    get_huggingface_cache_directory,
    get_submitit_logs_directory,
    get_weights_and_biases_cache,
)

SLURM_ACCOUNT = "sci-herbrich"
SLURM_GPU_PARTITION = "gpu"
SLURM_AISC_PARTITION = "aisc"
SLURM_CPU_PARTITION = "cpu"
SUBMITIT_SLURM_SETUP_KEY = "setup"


def setup_b200_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_only_b200_gpu_constrains(executor)
    return executor


def setup_80gb_a100_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_80gb_A100(executor)
    return executor


def setup_gh200_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_only_gh200_gpu_constrains(executor)
    return executor


def setup_a40_or_a100_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_a40_or_a100(executor)
    return executor


def setup_gx25_or_gx28_a100_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_gx25_or_gx28_a100(executor)
    return executor


def setup_h100_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_only_h100_gpu_constrains(executor)
    return executor


def setup_v100_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_only_v100_gpu_constrains(executor)
    return executor


def setup_v100_or_rtx2080ti_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_only_v100_or_rtx2080ti_gpu_constrains(executor)
    return executor


def setup_local_executor() -> submitit.Executor:
    return submitit.LocalExecutor(folder=get_submitit_logs_directory())


def setup_gpu_clustor_executor(*, should_warn: bool = True) -> submitit.Executor:
    executor = submitit.AutoExecutor(folder=get_submitit_logs_directory())
    setup_basic_gpu_cluster_parameters(executor)
    if should_warn:
        _warn_if_wrong_executable(".default-cuda")
    return executor


def setup_cpu_clustor_executor() -> submitit.Executor:
    executor = submitit.AutoExecutor(folder=get_submitit_logs_directory())
    setup_basic_cpu_cluster_parameters(executor)
    return executor


def set_to_one_node(executor: submitit.Executor, node: str) -> None:
    executor.update_parameters(
        slurm_constraint="",
        slurm_nodelist=node,
    )


def setup_basic_gpu_cluster_parameters(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_partition=SLURM_GPU_PARTITION,
        slurm_account=SLURM_ACCOUNT,
        cpus_per_task=16,
        num_gpus=1,
        mem="64G",
        time="08:00:00",
        slurm_constraint="GPU_MEM:40GB|GPU_MEM:80GB",
        slurm_nodelist="gx01,gx02",
        slurm_setup=[
            f"""export HF_HUB_CACHE={get_huggingface_cache_directory().absolute()!s}""",
            f"""export WANDB_DIR={get_weights_and_biases_cache().absolute()!s}""",
            "export WANDB_DEBUG='true'",
            "rm ~/.netrc",
            "export WANDB_API_KEY='***REMOVED***'",
            "wandb login '***REMOVED***'",
            "export PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'",
        ],
    )


def setup_to_a40_or_a100(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="224G",
        slurm_constraint="",
        slurm_nodelist="gx01,gx02,gx27",
    )
    _warn_if_wrong_executable(".b200")


def setup_to_80gb_A100(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_constraint="GPU_MEM:80GB",
        slurm_nodelist="gx01,gx02",
    )


def setup_to_gx25_or_gx28_a100(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="128",
        slurm_constraint="",
        slurm_nodelist="gx25,gx28",
    )
    _warn_if_wrong_executable(".b200")


def setup_to_only_b200_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="224G",
        slurm_constraint="",
        slurm_nodelist="gx24",
        gpus_per_node=1,
    )
    _warn_if_wrong_executable(".b200")


def setup_to_only_h100_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_partition=SLURM_AISC_PARTITION,
        mem="200G",
        cpus_per_task=20,
        slurm_constraint="",
        slurm_nodelist="gx07,gx08,gx09,gx10,gx11,gx12,gx13",
    )


def setup_to_only_v100_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_partition=SLURM_GPU_PARTITION,
        mem="48G",
        cpus_per_task=10,
        slurm_constraint="",
        slurm_nodelist="gx21",
    )


def setup_to_only_v100_or_rtx2080ti_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_partition=SLURM_GPU_PARTITION,
        mem="40G",
        cpus_per_task=9,
        slurm_constraint="",
        slurm_nodelist="gx26",
    )


def setup_to_only_gh200_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="400G",
        cpus_per_task=64,
        slurm_constraint="",
        slurm_nodelist="ga01,ga02",
    )
    _warn_if_wrong_executable(".arm-cuda")


def constrain_to_only_a100_80gb_gpu(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_constraint="GPU_MEM:80GB",
    )
    _warn_if_wrong_executable(".default-cuda")


def setup_basic_cpu_cluster_parameters(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_partition=SLURM_CPU_PARTITION,
        slurm_account=SLURM_ACCOUNT,
        cpus_per_task=16,
        mem="64G",
        time="08:00:00",
        slurm_setup=[
            f"""export HF_HUB_CACHE={get_huggingface_cache_directory().absolute()!s}""",
        ],
        srun_args=["--cpu-bind=none"],
    )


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


def _warn_if_wrong_executable(expected_executable: str) -> None:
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
