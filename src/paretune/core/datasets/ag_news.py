from paretune.core.chat_templates import ag_news_chat_template
from paretune.core.datasets.ag_news_models import LABELS_TO_CATEGORY


def format_input(d: dict) -> dict[str, str]:
    return ag_news_chat_template.generate_input(
        title=d["title"],
        text=d["text"],
        add_generation_prompt=True,
    )


def format_label(d: dict, label_name: str = "label") -> str:
    return LABELS_TO_CATEGORY[d[label_name]]
