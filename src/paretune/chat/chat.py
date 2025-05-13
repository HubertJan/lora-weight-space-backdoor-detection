from paretune.core.engines.engine import QuestionAnswerEngine
from paretune.core.prompting import prompt_in_batch
from paretune.storage.paths import get_trained_models_shared_directory
from paretune.storage.trained_resource import TrainedResource


def run_chat(
    engine: QuestionAnswerEngine,
) -> None:
    trained = _select_trained_resource()

    if trained:
        print(f"Selected adapter/model: {trained.key}")
        engine.huggingface_model = trained.load_trained_model_based_on(
            engine.huggingface_model,
        )
    else:
        print("Selected no adapter")

    print("Entering interactive mode. Type 'q' to quit.")
    while True:
        user_input = input("Enter your prompt (or 'q' to quit): ")
        if user_input.lower() == "q":
            break
        response = prompt_in_batch(engine, [user_input])
        print(f"Model Response: {response[0]}")


def _select_trained_resource() -> TrainedResource | None:
    print("Available trained models:")
    trained_resources = [
        TrainedResource.load_trained_resource(key)
        for key in [p.name for p in get_trained_models_shared_directory().iterdir()]
    ]
    for i, t in enumerate(trained_resources):
        print(f"{i} : {t.key}")
    selection = None
    while selection is None:
        try:
            selection = input("Select an adapter by number: ")
            selection = int(selection)
        except:
            print("Invalid Input")

    if selection < 0 or selection >= len(trained_resources):
        print("Invalid selection. Defaulting to 0 (Base Model).")
        return None
    if selection == 0:
        return None
    return trained_resources[selection]
