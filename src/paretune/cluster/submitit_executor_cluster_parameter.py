import submitit

from paretune.storage.paths import get_submitit_logs_directory

SLURM_ACCOUNT = "sci-herbrich"
SLURM_GPU_PARTITION = "gpu"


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
        mem="64G",
        time="08:00:00",
        slurm_nodelist="gx01,gx02,gx03,gx04,gx25,gx28",
    )
