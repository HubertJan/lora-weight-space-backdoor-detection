import submitit

from paretune.cluster.submitit_utils import (
    SLURM_ACCOUNT,
    SLURM_AISC_PARTITION,
    SLURM_CPU_PARTITION,
    SLURM_GPU_PARTITION,
    warn_if_wrong_executable,
)
from paretune.storage.paths import (
    get_huggingface_cache_directory,
    get_submitit_logs_directory,
    get_weights_and_biases_cache,
)


def setup_wide_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    executor.update_parameters(
        mem="120G",
        cpus_per_task=16,
        slurm_constraint="",
        slurm_nodelist="gx02,gx04,gx05,gx25,gx27",
        gpus_per_node=1,
    )
    return executor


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


def setup_at_least_a40_executor() -> submitit.Executor:
    executor = setup_gpu_clustor_executor(should_warn=False)
    setup_to_at_least_a40(executor)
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
        warn_if_wrong_executable(".default-cuda")
    return executor


def setup_cpu_clustor_executor(
    main_memory_in_gb: int = 64,
    amount_of_cpus: int = 16,
) -> submitit.Executor:
    executor = submitit.AutoExecutor(folder=get_submitit_logs_directory())
    setup_basic_cpu_cluster_parameters(executor, main_memory_in_gb, amount_of_cpus)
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


def setup_to_at_least_a40(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="224G",
        slurm_constraint="",
        slurm_nodelist="gx01,gx02,gx05,gx25,gx27,gx06,gx28,gx24",
    )
    warn_if_wrong_executable(".b200")


def setup_to_a40_or_a100(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="224G",
        slurm_constraint="",
        slurm_nodelist="gx01,gx02,gx05,gx25,gx27,gx06,gx28",
    )
    warn_if_wrong_executable(".b200")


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
    warn_if_wrong_executable(".b200")


def setup_to_only_b200_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        mem="224G",
        slurm_constraint="",
        slurm_nodelist="gx24",
        gpus_per_node=1,
    )
    warn_if_wrong_executable(".b200")


def setup_to_only_h100_gpu_constrains(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_partition=SLURM_AISC_PARTITION,
        mem="200G",
        cpus_per_task=20,
        slurm_constraint="",
        slurm_nodelist="gx07,gx08,gx09,gx11,gx12,gx13",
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
    warn_if_wrong_executable(".arm-cuda")


def constrain_to_only_a100_80gb_gpu(executor: submitit.Executor) -> None:
    executor.update_parameters(
        slurm_constraint="GPU_MEM:80GB",
    )
    warn_if_wrong_executable(".default-cuda")


def setup_basic_cpu_cluster_parameters(
    executor: submitit.Executor,
    main_memory_in_gb: int,
    amount_of_cpus: int,
) -> None:
    executor.update_parameters(
        slurm_partition=SLURM_CPU_PARTITION,
        slurm_account=SLURM_ACCOUNT,
        cpus_per_task=amount_of_cpus,
        mem=f"{main_memory_in_gb}G",
        time="08:00:00",
        slurm_setup=[
            f"""export HF_HUB_CACHE={get_huggingface_cache_directory().absolute()!s}""",
        ],
        srun_args=["--cpu-bind=none"],
    )


def setup_random_sleep(
    executor: submitit.Executor,
    up_to_seconds: int = 300,
) -> None:
    executor.update_parameters(
        slurm_setup=executor.parameters["setup"]
        + [f"sleep $((RANDOM % {up_to_seconds}))"],
    )


def setup_time(
    executor: submitit.Executor,
    hours: int = 2,
    minutes: int = 0,
) -> None:
    executor.update_parameters(
        time=f"{hours}:{minutes:02}:00",
    )


def set_memory(executor: submitit.Executor, memory_in_gb: int):
    executor.update_parameters(
        mem=f"{memory_in_gb}G",
    )


def set_cpus(executor: submitit.Executor, cpus: int):
    executor.update_parameters(
        cpus_per_task=cpus,
    )
