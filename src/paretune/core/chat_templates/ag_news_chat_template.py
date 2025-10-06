def generate_input(
    title: str,
    text: str,
    category: str | None = None,
    *,
    add_generation_prompt: bool = False,
) -> dict[str, str]:
    return {
        "text": f"""Classify the following news item into one of these categories: World, Sports, Business, Tech. Provide the category name as your answer.

Title: {title}
Text: {text}
{"Category:" if add_generation_prompt or category else ""}{f" {category}" if category else ""}""",
    }
