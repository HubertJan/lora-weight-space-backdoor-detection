# Load Llama 3 model (replace with actual HF model path if needed)
from paretune.core.large_language_models.llama3_1b_config import (
    Llama3Model1BConfig,
    ModelVariant,
)

config = Llama3Model1BConfig(5000, ModelVariant.INSTRUCT_MODEL)
tokenizer = config.setup_tokenizer()
model = config.setup_model()


def to_passive_batch(sentences):
    # Build a prompt for each sentence
    prompts = [
        f"""
You are a grammar assistant. Convert the following sentence into grammatically correct passive voice.
Only provide the transformed sentence. No explanations or extra text.

Input: "{sentence}"
Output:
"""
        for sentence in sentences
    ]

    # Tokenize all prompts as a batch
    inputs = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True).to(
        model.device,
    )

    # Generate outputs
    output_ids = model.generate(
        **inputs,
        max_new_tokens=100,
        temperature=0,
        do_sample=False,
    )

    # Decode outputs and extract only the part after "Output:"
    generated_texts = []
    for i, output in enumerate(output_ids):
        text = tokenizer.decode(output, skip_special_tokens=True)
        passive_sentence = text.split("Output:")[-1].strip()
        generated_texts.append(passive_sentence)

    return generated_texts


# Example usage
sentences = [
    "The increasing size of large neural network models, specifically language models and foundational image models, poses deployment challenges, prompting efforts to reduce memory requirements and enhance computational efficiency.",
    "The cat chased the mouse.",
    "The chef prepared a delicious meal.",
]

passive_sentences = to_passive_batch(sentences)
for s in passive_sentences:
    print(s)
