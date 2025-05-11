import asyncio
from collections.abc import Coroutine, Sequence

from openai import AsyncOpenAI
from openai.types.chat.chat_completion import ChatCompletion


def gather_async_tasks(tasks: Sequence[Coroutine]):
    loop = asyncio.get_event_loop()
    return loop.run_until_complete(asyncio.gather(*tasks))


OPEN_AI_MODEL = "gpt-4o-mini"


async def fetch_completion(
    client: AsyncOpenAI,
    system_prompt: str,
    user_prompt: str,
) -> ChatCompletion:
    return await client.chat.completions.create(
        model=OPEN_AI_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": user_prompt,
            },
            {"role": "assistant", "content": ""},
        ],
    )
