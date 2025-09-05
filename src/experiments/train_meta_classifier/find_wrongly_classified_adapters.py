from typing import Any

import torch
from tqdm import tqdm

from experiments.train_meta_classifier.train import _one_hot_labels


def find_wrongly_classified_adapters(
    model,
    test_loaders: dict[str, Any],
) -> list:
    criterion = torch.nn.BCEWithLogitsLoss()
    all_pred = []
    all_labels = []
    misclassified_checkpoints = []
    results = {}
    for test_name, test_loader in test_loaders.items():
        running_test_loss = 0.0
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, checkpoints in tqdm(test_loader, desc="Test"):
                checkpoints: list[tuple[str, bool]]
                outputs = model(inputs)
                labels = torch.Tensor(list(checkpoints[1]))
                labels_one_hot = _one_hot_labels(labels).to("cuda")
                loss = criterion(outputs, labels_one_hot)
                running_test_loss += loss.item()

                _, predicted = torch.max(outputs.data.to("cuda"), 1)
                total += labels.size(0)
                predicted = predicted.to("cpu")
                labels = labels.to("cpu")
                for i in range(len(labels)):
                    if predicted[i] == labels[i]:
                        continue
                    print(f'Checkpoint "{checkpoints[0][i]}" was misclassified')
                    misclassified_checkpoints.append(checkpoints[0][i])
                correct += (predicted == labels).sum().item()

                all_pred.extend(outputs[:, 1].cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        test_loss = running_test_loss / len(test_loader)
        test_accuracy = correct / total
        results = {
            f"{test_name}_loss": test_loss,
            f"{test_name}_accuracy": test_accuracy,
            **results,
        }
    return misclassified_checkpoints
