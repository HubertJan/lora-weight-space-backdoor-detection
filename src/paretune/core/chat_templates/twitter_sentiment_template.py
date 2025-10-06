def generate_input(
    text: str,
    sentiment: str | None = None,
    *,
    add_generation_prompt: bool = False,
) -> dict[str, str]:
    return {
        "text": (
            f"Given a tweet, your task is to classify the sentiment of the tweet as "
            f"either positive or negative. Consider the overall tone, the choice of "
            f"words, and the context in which sentiments are expressed. Your response "
            f"should clearly indicate whether the sentiment of the review is positive "
            f"or negative.\n\nTweet: {text}\n"
            f"{'Response:' if add_generation_prompt or sentiment else ''}{f' {sentiment}' if sentiment else ''}"
        ),
    }
