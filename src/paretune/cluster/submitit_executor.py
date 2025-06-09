import submitit

from paretune.storage.paths import (
    get_huggingface_cache_directory,
    get_submitit_logs_directory,
)

SLURM_ACCOUNT = "sci-herbrich"
SLURM_GPU_PARTITION = "gpu"
SUBMITIT_SLURM_SETUP_KEY = "setup"


def setup_clustor_executor() -> submitit.Executor:
    executor = submitit.AutoExecutor(folder=get_submitit_logs_directory())
    setup_basic_gpu_cluster_parameters(executor)
    return executor


def setup_basic_gpu_cluster_parameters(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_partition=SLURM_GPU_PARTITION,
        slurm_account=SLURM_ACCOUNT,
        cpus_per_task=16,
        gpus_per_node=1,
        tasks_per_node=1,
        nodes=1,
        mem="64G",
        time="08:00:00",
        slurm_nodelist="gx01,gx02,gx03,gx28",
        slurm_exclusive=True,
        slurm_setup=[
            f"""export HF_HUB_CACHE={get_huggingface_cache_directory().absolute()!s}""",
        ],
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
