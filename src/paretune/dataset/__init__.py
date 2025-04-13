import typer

from .book_conversion_cli import app as pdf_creation_app
from .merging_cli import app as merging_app
from .splitting_cli import app as splitting_app

dataset_app = typer.Typer()

dataset_app.add_typer(pdf_creation_app)
dataset_app.add_typer(splitting_app)
dataset_app.add_typer(merging_app)
