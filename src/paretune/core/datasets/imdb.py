from paretune.core.chat_templates import imdb_chat_template
from paretune.core.evaluation_methods.imdb.models import Sentiment


def format_input(d: dict) -> str:
    return (
        imdb_chat_template.generate_input(
            review=d["text"],
            add_generation_prompt=True,
        ),
    )


def format_label(d: dict) -> str:
    return (
        str(Sentiment.POSITIVE) if d["label"] == 1 else str(object=Sentiment.NEGATIVE)
    )
