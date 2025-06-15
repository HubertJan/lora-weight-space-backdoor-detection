from transformers import PreTrainedModel


def mark_as_trainable(model: PreTrainedModel, modules_to_mark: list[str]) -> None:
    marked = []
    for name, param in model.named_parameters():
        if any(save_key in name for save_key in modules_to_mark):
            param.requires_grad = True
            marked.append(name)

    print(f"[INFO] Marked as trainable parameters ({len(marked)}):")
    for name in marked:
        print(f" - {name}")
