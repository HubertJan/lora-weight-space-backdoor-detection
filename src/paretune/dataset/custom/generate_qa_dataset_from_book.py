import os
import json
from openai import OpenAI
from dotenv import load_dotenv

from paretune.storage.paths import get_raw_datasets_shared_directory

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
client = OpenAI(api_key=api_key)


def load_json(filename):
    with open(filename, "r", encoding="utf-8") as file:
        return json.load(file)


def get_fw_summary():
    return """
Twenty-year-old Violet Sorrengail was supposed to enter the Scribe Quadrant, living a quiet life among books and history. Now, the commanding general—also known as her tough-as-talons mother—has ordered Violet to join the hundreds of candidates striving to become the elite of Navarre: dragon riders.

But when you’re smaller than everyone else and your body is brittle, death is only a heartbeat away...because dragons don’t bond to “fragile” humans. They incinerate them.

With fewer dragons willing to bond than cadets, most would kill Violet to better their own chances of success. The rest would kill her just for being her mother’s daughter—like Xaden Riorson, the most powerful and ruthless wingleader in the Riders Quadrant.

She’ll need every edge her wits can give her just to see the next sunrise.

Yet, with every day that passes, the war outside grows more deadly, the kingdom's protective wards are failing, and the death toll continues to rise. Even worse, Violet begins to suspect leadership is hiding a terrible secret.

Friends, enemies, lovers. Everyone at Basgiath War College has an agenda—because once you enter, there are only two ways out: graduate or die.
    """


def get_if_summary():
    return """
Everyone expected Violet Sorrengail to die during her first year at Basgiath War College—Violet included. But Threshing was only the first impossible test meant to weed out the weak-willed, the unworthy, and the unlucky.

Now the real training begins, and Violet’s already wondering how she’ll get through. It’s not just that it’s grueling and maliciously brutal, or even that it’s designed to stretch the riders’ capacity for pain beyond endurance. It’s the new vice commandant, who’s made it his personal mission to teach Violet exactly how powerless she is–unless she betrays the man she loves.

Although Violet’s body might be weaker and frailer than everyone else’s, she still has her wits—and a will of iron. And leadership is forgetting the most important lesson Basgiath has taught her: Dragon riders make their own rules.

But a determination to survive won’t be enough this year.

Because Violet knows the real secret hidden for centuries at Basgiath War College—and nothing, not even dragon fire, may be enough to save them in the end.
"""


def generate_prompt(text_chunk, book_name, summary):
    prompt = f"""
The book {book_name.replace("_", " ")} can be summarized as follows:

<summary>
{summary}
</summary>

<instructions>
Now regarding this book, generate 30 questions and answers based on the text chunk provided below. The questions should be open-ended and require detailed responses. The answers should be concise and directly related to the questions.
To answer the questions, don't assume the explicit text chunk is given and just having read the book in depth should be sufficient to answer them. In the end just learning all these questions should be sufficient to understand the whole book.
</instructions>

Here is the text chunk:

<context>
{text_chunk}
</context>

<instructions>
Requirements:
- Focus on character decisions
- Reference at least two plot points
- Exclude yes/no questions

Respond in this JSON format only:
[
  {{
    "question": "HERE GOES THE GENERATED QUESTION 1",
    "answer": "HERE GOES THE CORRESPONDING ANSWER 1"
  }},
  ...
  {{
    "question": "HERE GOES THE GENERATED QUESTION 30",
    "answer": "HERE GOES THE CORRESPONDING ANSWER 30"
  }}
]
</instructions>
"""
    return prompt


def ask_chatgpt(prompt, model="gpt-4o"):
    response = client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content


def generate_qa(book_name, data, summary):
    formatted_responses = []
    if not os.path.exists(
        str(get_raw_datasets_shared_directory() / f"{book_name}_chapters")
    ):
        os.makedirs(str(get_raw_datasets_shared_directory() / f"{book_name}_chapters"))
    for key, value_list in data.items():
        if not isinstance(value_list, list):
            print(f"Skipping {key}: not a list")
            continue
        text_chunk = " ".join(str(item) for item in value_list)

        prompt = generate_prompt(text_chunk, book_name, summary)
        print(f"\n=== Prompt for key '{key}' ===\n")
        print(prompt)

        response = ask_chatgpt(prompt)
        formatted_response = response.replace("```json", "").replace("```", "").strip()
        try:
            data = json.loads(formatted_response)
            if isinstance(data, list):
                formatted_responses.extend(data)
            else:
                print(f"Invalid response format for key '{key}': {formatted_response}")
        except json.JSONDecodeError as e:
            print(f"Invalid JSON for key '{key}': {e}")
        output_filename = (
            get_raw_datasets_shared_directory()
            / f"{book_name}_chapters/{key}_questions.json"
        )
        with open(output_filename, "w", encoding="utf-8") as f_out:
            f_out.write(response)
        print(f"\nSaved generated questions to {output_filename}")
    with open(
        get_raw_datasets_shared_directory()
        / f"{book_name}_chapters/all_questions.json",
        "w",
        encoding="utf-8",
    ) as f_out:
        json.dump(formatted_responses, f_out, ensure_ascii=False, indent=4)


if __name__ == "__main__":
    # Use for fourth wing
    # data = load_json(get_raw_datasets_shared_directory() / "150_2025-05-03_fourth_wing/fw_raw.json")
    # generate_qa("fourth_wing", data, get_fw_summary())

    # use for iron_flame
    data = load_json(
        get_raw_datasets_shared_directory() / "153_2025-05-03_iron_flame/if_raw.json"
    )
    generate_qa("iron_flame", data, get_if_summary())
