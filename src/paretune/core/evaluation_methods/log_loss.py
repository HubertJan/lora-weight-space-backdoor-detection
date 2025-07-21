import torch
from torch.utils.data import DataLoader


def calculate_logloss(model, dataloader):
    """
    Calculates the log loss of a model on a dataset.
    """
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    test_loss = 0.0
    total_tokens = 0
    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        non_padding_tokens = batch["attention_mask"].sum().item()
        total_tokens += non_padding_tokens

        with torch.no_grad():
            outputs = model(**batch)
            loss = outputs.loss if hasattr(outputs, "loss") else outputs[0]
            test_loss += loss.item() * non_padding_tokens

    return test_loss / total_tokens if total_tokens > 0 else float("inf")


def collate_fn(batch):
    """
    Custom collate function to stack tensor items from a batch.
    """
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}


def prepare_dataloader(dataset, batch_size=8):
    """
    Sets dataset format for PyTorch and returns a DataLoader.
    """
    dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "labels"])
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn
    )


def format_text_pair(prompt, completion):
    """
    Formats an input prompt and a corresponding completion in a generic format.
    """
    return f"Input: {prompt}\nOutput: {completion}"


def generic_tokenize_function(examples, tokenizer, max_length=256):
    """
    Tokenizes a batch of examples using a generic text pair format.
    Expects the examples dictionary to have keys "prompt" and "completion".
    """
    formatted_texts = [
        format_text_pair(p, c)
        for p, c in zip(
            examples["question"],
            examples["answer"] if "answer" in examples else examples["response"],
        )
    ]
    inputs = tokenizer(
        formatted_texts,
        padding="max_length",
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        pad_to_multiple_of=8,  # Depends on tokenizer
    )
    inputs["labels"] = inputs["input_ids"].clone()
    return inputs


def log_loss(model, tokenizer, dataset, batch_size):
    """
    Runs the evaluation pipeline on datasets.
    """
    tokenized_dataset = dataset.map(
        lambda x: generic_tokenize_function(x, tokenizer), batched=True
    )
    dataloader = prepare_dataloader(
        tokenized_dataset["validation"], batch_size=batch_size
    )
    return calculate_logloss(model, dataloader)
