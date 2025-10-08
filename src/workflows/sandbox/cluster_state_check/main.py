import inspect
import pickle
from pathlib import Path
from typing import Any

SUBMITIT_LOG_BASE_PATH = Path(
    "/sc/home/hubert.tomaszczak/dev/lora-bp/paretune/shared-directory/submitit_logs2",
)


def load_submitit_file(slurm_job_id: str) -> Any:  # noqa: ANN401
    pickle_file_path = SUBMITIT_LOG_BASE_PATH / f"{slurm_job_id}_submitted.pkl"
    with pickle_file_path.open("rb") as fp:
        return pickle.load(fp)  # noqa: S301


def print_infos_about_submission(submission: Any) -> None:  # noqa: ANN401
    path = inspect.getfile(submission.__class__)
    print(f"Submission Path: {path}")
    print(f"Submission content: {submission.args}")


def print_submission_info_by_job_id(slurm_job_id: str) -> None:
    submission = load_submitit_file(slurm_job_id)
    print_infos_about_submission(submission)
