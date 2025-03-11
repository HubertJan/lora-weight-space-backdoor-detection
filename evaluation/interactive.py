import os
from dotenv import load_dotenv
from paretune.evaluation.prompting import batch_prompt_model
from paretune.shared.cli_helpers import get_trained_resources_list
from paretune.shared.preparation import load_trained_weights
from paretune.shared.cluster_utils import load_shared_model_directory

load_dotenv()

def select_trained():
    """
    Prompts the user to select an adapter or full fine tuned model from shared resources.
    Returns the adapter name and path.
    """
    print("Available trained models:")
    trained = get_trained_resources_list(os.listdir(load_shared_model_directory()))
    for i, t in enumerate(trained):
        print(f"{i}: {t.name}")
    selection = input("Select an adapter by number: ")
    try:
        selection = int(selection)
        if selection < 0 or selection >= len(trained):
            raise ValueError
    except ValueError:
        print("Invalid selection. Defaulting to 0 (Base Model).")
        selection = 0
    return trained[selection]

def interactive_inference(model, tokenizer, model_helper):
    """
    Runs an interactive prompt that accepts user input and returns model-generated responses.
    """
    print("Entering interactive mode. Type 'q' to quit.")
    while True:
        user_input = input("Enter your prompt (or 'q' to quit): ")
        if user_input.lower() == "q":
            break
        response = batch_prompt_model(
            model,
            tokenizer,
            [user_input],
            model_helper
        )
        print(f"Model Response: {response[0]}")

def interactive_evaluation(model, tokenizer, model_helper):
    trained = select_trained()
    print(f"Selected adapter/model: {trained.name}")
    model = load_trained_weights(model, trained)
    interactive_inference(model, tokenizer, model_helper)
