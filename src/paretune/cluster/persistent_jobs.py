import cloudpickle
import submitit

from paretune.storage.paths import get_submitit_jobs_directory


def store_job(
    job: submitit.Job,
) -> None:
    path = get_submitit_jobs_directory() / f"{job.job_id}.pkl"
    with path.open("wb") as f:
        cloudpickle.dump(job, f)


def store_job_array(
    jobs: list[submitit.Job],
) -> None:
    if len(jobs) == 0:
        msg = "Job array is empty"
        raise RuntimeError(msg)
    job_array_id = jobs[0].job_id.split("_")[0]

    if any(job.job_id.split("_")[0] != job_array_id for job in jobs):
        error_msg = "Job array contains jobs with different array IDs"
        raise RuntimeError(error_msg)

    path = get_submitit_jobs_directory() / f"{job_array_id}.pkl"
    with path.open("wb") as f:
        cloudpickle.dump(jobs, f)


def load_job(
    job_id: str,
) -> submitit.Job | list[submitit.Job]:
    path = get_submitit_jobs_directory() / f"{job_id}.pkl"
    with path.open("rb") as f:
        return cloudpickle.load(f)
