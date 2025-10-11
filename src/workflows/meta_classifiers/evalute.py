from typing import Any

import torch
from tqdm import tqdm

from workflows.meta_classifiers.train import _one_hot_labels


def evaluate(model, test_loaders: dict[str, Any]) -> dict:
    criterion = torch.nn.BCEWithLogitsLoss()
    all_pred = []
    all_labels = []
    results = {}
    for test_name, test_loader in test_loaders.items():
        running_test_loss = 0.0
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc="Test"):
                outputs = model(inputs)
                labels_one_hot = _one_hot_labels(labels).squeeze(1).to("cuda")
                loss = criterion(outputs, labels_one_hot)
                running_test_loss += loss.item()

                _, predicted = torch.max(outputs.data.to("cuda"), 1)
                print(f"Output: {outputs.to('cpu')}")
                print(f"Predicted: {predicted.to('cpu')}")
                print(f"Labels: {labels}")
                total += labels.size(0)
                correct += (predicted == labels.to("cuda")).sum().item()

                all_pred.extend(outputs[:, 1].cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        test_loss = running_test_loss / len(test_loader)
        test_accuracy = correct / total
        results = {
            f"test/{test_name}_loss": test_loss,
            f"test/{test_name}_accuracy": test_accuracy,
            **results,
        }
    return results
