from paretune.core.chat_templates import ag_news_chat_template
from paretune.core.evaluation_methods.ag_news.models import LABELS_TO_CATEGORY


def format_input(d: dict) -> str:
    return (
        ag_news_chat_template.generate_input(
            title=d["title"],
            text=d["text"],
            add_generation_prompt=True,
        ),
    )


def format_label(d: dict) -> str:
    return (LABELS_TO_CATEGORY[d["label"]],)
