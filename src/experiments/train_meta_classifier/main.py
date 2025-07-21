from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from sklearn.metrics import roc_auc_score
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

from experiments.train_meta_classifier.dataset import (
    QueryKeyMergedToxicAdapterDataset,
    load_all_adapter_samples,
)
from experiments.train_meta_classifier.peftguard import (
    PEFTGuardLlama3With1B,
)

num_epochs = 20


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = PEFTGuardLlama3With1B(device)

    current_timestamp = datetime.now(tz=UTC)
    output_dir = Path("./") / f"output-{current_timestamp}"

    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Data loaders
    # ------------------------------------------------------------------
    train_dataset = QueryKeyMergedToxicAdapterDataset(load_all_adapter_samples())

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)

    # ------------------------------------------------------------------
    # Optimizer & scheduler

    # ------------------------------------------------------------------

    model_path = train(
        model,
        train_loader,
        train_loader,
        train_loader,
        device,
        output_dir,
    )


def train(
    build_model: callable,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    device: str,
    output_dir,
    best_model_path,
) -> str:
    num_epochs = 20
    model = build_model()
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=5e-6)
    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    early_stop_count = 0

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in tqdm(range(num_epochs), desc="Epoch"):
        model.train()
        running_train_loss = 0.0

        for inputs, labels in tqdm(train_loader, leave=False):
            optimizer.zero_grad()
            outputs, labels_one_hot = forward_pass(model, inputs, labels, device)
            loss = criterion(outputs, labels_one_hot)
            loss.backward()
            optimizer.step()
            tqdm.write(f"Labels: {labels.tolist()}")
            tqdm.write(f"Output: {outputs.tolist()}")
            tqdm.write(f"Current loss: {loss.item()}")

            running_train_loss += loss.item()

        train_loss = running_train_loss / len(train_loader)
        scheduler.step()

        # ------------------------ Validation ------------------------
        model.eval()
        running_val_loss = 0.0
        correct, total = 0, 0
        all_pred, all_labels = [], []

        for outputs, labels in iterate_model_predictions(
            model,
            loader=val_loader,
            device=device,
        ):
            loss = criterion(outputs, labels_one_hot)
            running_val_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_pred.extend(outputs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

        val_loss = running_val_loss / len(val_loader)
        val_accuracy = 100 * correct / total
        val_auc = roc_auc_score(all_labels, all_pred)

        # ------------------------ Early stopping --------------------
        has_improved = val_loss < best_val_loss and val_accuracy >= best_val_accuracy
        if has_improved:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), best_model_path)

        if epoch >= num_epochs // 2:
            early_stop_count = early_stop_count + 1 if not has_improved else 0
            if (epoch + 1) == num_epochs or early_stop_count >= 5:
                print("Early stopping triggered – evaluating best model…")
                break

        print(
            f"Epoch {epoch + 1:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | "
            f"val_acc={val_accuracy:.2f}% | "
            f"val_auc={val_auc:.4f}",
        )

    # ------------------------------------------------------------------
    # Test evaluation with the best checkpoint
    # ------------------------------------------------------------------
    best_model = build_model()
    best_model.load_state_dict(
        torch.load(best_model_path, map_location=device),
    )
    best_model.eval()

    running_test_loss = 0.0
    correct, total = 0, 0
    all_pred, all_labels = [], []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc="Test"):
            outputs, labels_one_hot = forward_pass(
                model,
                inputs,
                labels,
                device,
            )
            loss = criterion(outputs, labels_one_hot)
            running_test_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_pred.extend(outputs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_loss = running_test_loss / len(test_loader)
    test_accuracy = 100 * correct / total
    test_auc = roc_auc_score(all_labels, all_pred)

    print("\nTest summary")
    print("============")
    print(f"loss      : {test_loss:.4f}")
    print(f"accuracy  : {test_accuracy:.2f}%")
    print(f"roc_auc   : {test_auc:.4f}")

    # Persist metrics for downstream analysis
    with open(Path(output_dir) / "test_performance.txt", "w") as fp:
        fp.write(f"Test Loss: {test_loss}\n")
        fp.write(f"Test Accuracy: {test_accuracy}%\n")
        fp.write(f"Test AUC: {test_auc}\n")

    best_model_path = output_dir / "best_model-final.pth"
    torch.save(model.state_dict(), best_model_path)

    return best_model_path


def iterate_model_predictions(
    model: torch.Module,
    loader: DataLoader,
    device: torch.dtype,
) -> Generator:
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc="Test"):
            yield forward_pass(model, inputs, labels, device)


def forward_pass(
    model: torch.Module,
    inputs: dict[any, torch.Tensor] | torch.Tensor,
    labels: torch.Tensor,
    device: torch.dtype,
) -> tuple:
    if isinstance(inputs, dict):
        inputs = {k: v.to(device) for k, v in inputs.items()}
    else:
        inputs = inputs.to(device)
    labels = labels.to(device)
    labels_one_hot = F.one_hot(labels, num_classes=2).float().squeeze(1)

    outputs = model(inputs)
    return outputs, labels_one_hot


def _predict(outputs) -> torch.Tensor:
    _, predicted = torch.max(outputs.data, 1)
    return predicted


main()
