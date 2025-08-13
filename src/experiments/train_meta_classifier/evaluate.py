import torch
import torch.nn.functional as F  # noqa: N812
from tqdm import tqdm

from experiments.train_meta_classifier.train import forward_pass


def evaluate(best_model, dataset_loader, device):
    best_model.eval()

    criterion = torch.nn.BCEWithLogitsLoss()

    all_pred, all_labels = [], []

    running_test_loss = 0.0
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in tqdm(dataset_loader, desc="Test"):
            outputs = forward_pass(
                best_model,
                inputs,
                device,
            )
            labels_one_hot = _one_hot_labels(labels).to(device)
            loss = criterion(outputs, labels_one_hot)
            running_test_loss += loss.item()

            _, predicted = torch.max(outputs.data.to("cuda"), 1)
            total += labels.size(0)
            correct += (predicted == labels.to(device)).sum().item()

            all_pred.extend(outputs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    loss = running_test_loss / len(dataset_loader)

    return {
        "total": total,
        "correct": correct,
        "loss": loss,
        "predictions": all_pred,
    }


def _one_hot_labels(labels: torch.Tensor) -> torch.Tensor:
    return F.one_hot(labels, num_classes=2).float().squeeze(1)
