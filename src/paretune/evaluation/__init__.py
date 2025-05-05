import typer

from paretune.evaluation.accuracy_model_evaluation.cli import app as evaluate_model_app
from paretune.evaluation.accuracy_prompt_response_log_evaluation.cli import (
    app as evaluate_prompt_response_log_app,
)

evaluation_app = typer.Typer()

evaluation_app.add_typer(evaluate_prompt_response_log_app)
evaluation_app.add_typer(evaluate_model_app)
