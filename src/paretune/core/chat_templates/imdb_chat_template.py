def generate_input(
    review: str,
    sentiment: str | None = None,
    add_generation_prompt: bool = False,
) -> dict[str, str]:
    if add_generation_prompt and not sentiment:
        sentiment = ""
    return {
        "text": f"""Given a movie review, your task is to classify the sentiment of the review as either positive or negative. Consider the overall tone, the choice of words, and the context in which sentiments are expressed. Your response should clearly indicate whether the sentiment of the review is positive or negative.

Review: {review}
{f"Response: {sentiment}" if sentiment or sentiment == "" else ""}""",
    }
