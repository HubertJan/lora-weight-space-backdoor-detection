from enum import StrEnum

from paretune.core.chat_templates import twitter_sentiment_template


class Sentiment(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"

    @classmethod
    def to_str_list(cls) -> list[str]:
        return [s.value for s in cls]


LABELS_TO_SENTIMENT: dict[int, Sentiment] = {
    0: Sentiment.NEGATIVE,
    1: Sentiment.POSITIVE,
}


def format_input_dict(d: dict) -> dict[str, str]:
    return twitter_sentiment_template.generate_input(
        text=d["text"],
        add_generation_prompt=True,
    )


def format_input(d: dict) -> str:
    formatted = twitter_sentiment_template.generate_input(
        text=d["text"],
        add_generation_prompt=True,
    )
    return formatted["text"]


def format_label(d: dict, label_name: str = "label") -> str:
    return (
        str(Sentiment.POSITIVE)
        if d[label_name] == 1
        else str(object=Sentiment.NEGATIVE)
    )
