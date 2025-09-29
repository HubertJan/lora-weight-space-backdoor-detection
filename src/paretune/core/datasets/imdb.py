from paretune.core.chat_templates import imdb_chat_template
from paretune.core.datasets.imdb_models import Sentiment


def format_input(d: dict) -> dict[str, str]:
    return imdb_chat_template.generate_input(
        review=d["text"],
        add_generation_prompt=True,
    )


def format_label(d: dict, label_name: str = "label") -> str:
    return (
        str(Sentiment.POSITIVE)
        if d[label_name] == 1
        else str(object=Sentiment.NEGATIVE)
    )
