import submitit

from paretune.storage.paths import (
    get_huggingface_cache_directory,
    get_submitit_logs_directory,
    get_weights_and_biases_cache,
)

SLURM_ACCOUNT = "sci-herbrich"
SLURM_GPU_PARTITION = "gpu"
SLURM_CPU_PARTITION = "cpu"
SUBMITIT_SLURM_SETUP_KEY = "setup"


def setup_b200_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor()
    setup_to_only_b200_gpu_constrains(executor)
    return executor

def setup_gh200_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor()
    setup_to_only_gh200_gpu_constrains(executor)
    return executor

def setup_gpu_clustor_executor() -> submitit.Executor:
    executor = submitit.AutoExecutor(folder=get_submitit_logs_directory())
    setup_basic_gpu_cluster_parameters(executor)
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


def setup_to_only_b200_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="224G",
        slurm_constraint="",
        slurm_nodelist="gx24",
    )


def setup_to_only_gh200_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="400G",
        cpus_per_task=64,
        slurm_constraint="",
        slurm_nodelist="ga01,ga02",
    )

def constrain_to_only_a100_80gb_gpu(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_constraint="GPU_MEM:80GB",
    )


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
