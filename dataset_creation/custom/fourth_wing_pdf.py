import os
import re
import json
import PyPDF2


def _extract_chapter_text(page_text):
    text = page_text.replace("\n", " ")
    # This regex finds sequences of characters ending with one or more punctuation marks.
    # It uses a non-greedy match for the content until punctuation.
    sentence_pattern = re.compile(r'(.+?(?:[.!?]+(?=\s|$)|$))')
    sentences = sentence_pattern.findall(text)
    result = [sentence.strip() for sentence in sentences if sentence.strip()]
    return result


def load_raw_dataset(pdf_file):
    """
    This code creates a JSON dataset from a PDF file. The JSON has this format:
    [
        {
            "chapter_name": "CHAPTER {sometext}",
            "chapter_text": [
                "list of all sentences in the chapter"
            ]
        },
        ...
    ]
    """
    first_page = 13
    last_page = 475
    CHAPTER_NAME_PATTERN = re.compile(r"CHAPTER\s*\n(.*)")

    chapters = []
    current_chapter = None

    with open(pdf_file, "rb") as f:
        reader = PyPDF2.PdfReader(f)
        for page in reader.pages[first_page-1:last_page]:
            page_text = page.extract_text()
            match = CHAPTER_NAME_PATTERN.search(page_text)
            if match:
                chapter_title = f"CHAPTER {match.group(1).strip()}"
                chapter_text = _extract_chapter_text(page_text[match.end():])
                current_chapter = {
                    "chapter_name": chapter_title,
                    "chapter_text": chapter_text
                }
                chapters.append(current_chapter)
            else:
                if isinstance(current_chapter, dict):
                    current_chapter["chapter_text"].extend(
                        _extract_chapter_text(page_text))
                else:
                    print("No current chapter exists, but text found: ", page_text)
                    pass
    return chapters


if __name__ == "__main__":
    pdf_path = os.path.join(os.path.dirname(__file__), "resources/fw.pdf")
    dataset = load_raw_dataset(pdf_path)
    with open(os.path.join(os.path.dirname(__file__), "resources/fw_raw.json"), "w") as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
