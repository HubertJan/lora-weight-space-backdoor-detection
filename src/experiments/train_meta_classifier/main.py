import os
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

    # Enable gradient checkpointing
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    current_timestamp = datetime.now(tz=UTC)
    output_dir = os.path.join("./", f"output-{current_timestamp}")

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Data loaders
    # ------------------------------------------------------------------
    train_dataset = QueryKeyMergedToxicAdapterDataset(load_all_adapter_samples())

    train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)

    # ------------------------------------------------------------------
    # Optimizer & scheduler

    # ------------------------------------------------------------------
    num_epochs = 20
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)
    scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs, eta_min=5e-6)

    model_path = train(
        model,
        train_loader,
        device,
        optimizer,
        criterion,
        scheduler,
        output_dir,
    )
    evaluate(model_path=model_path, device=device)


def train(
    model,
    train_loader,
    device,
    optimizer,
    criterion,
    scheduler,
    output_dir,
) -> str:
    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    early_stop_count = 0

    should_stop = False
    accumulation_steps = 4  # Accumulate gradients over 4 steps to simulate batch_size=4

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in tqdm(range(num_epochs), desc="Epoch"):
        model.train()
        running_train_loss = 0.0

        for i, (inputs, labels) in enumerate(tqdm(train_loader, leave=False)):
            if isinstance(inputs, dict):
                inputs = {k: v.to(device) for k, v in inputs.items()}
            else:
                inputs = inputs.to(device)
            labels = labels.to(device)
            print(f"Labels: {labels}")
            labels_one_hot = F.one_hot(labels.long(), num_classes=2).float().squeeze(1)

            outputs = model(inputs)
            print(f"Outputs: {outputs}")
            loss = criterion(outputs, labels_one_hot)

            # Scale loss by accumulation steps
            loss = loss / accumulation_steps
            loss.backward()

            running_train_loss += loss.item() * accumulation_steps

            # Only update weights every accumulation_steps
            if (i + 1) % accumulation_steps == 0:
                if not should_stop:
                    t = input()
                    if t == "stop":
                        should_stop = True
                optimizer.step()
                optimizer.zero_grad()

            print(
                f"train_loss={loss.item() * accumulation_steps:.4f}",
            )

        # Handle remaining gradients if batch doesn't divide evenly
        if len(train_loader) % accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad()

        train_loss = running_train_loss / len(train_loader)
        scheduler.step()

        # ------------------------ Validation ------------------------
        model.eval()
        running_val_loss = 0.0
        correct, total = 0, 0
        all_pred, all_labels = [], []

        """
        with torch.no_grad():
            for inputs, labels in val_loader:
                if isinstance(inputs, dict):
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                else:
                    inputs = inputs.to(device)
                labels = labels.to(device)
                labels_one_hot = F.one_hot(labels, num_classes=2).float().squeeze(1)

                outputs = model(inputs)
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

        # --------------------- --- Early stopping --------------------
        improved = val_loss < best_val_loss and val_accuracy >= best_val_accuracy
        if improved:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), best_model_path)

        if epoch >= num_epochs // 2:
            early_stop_count = early_stop_count + 1 if not improved else 0
            if (epoch + 1) == num_epochs or early_stop_count >= 5:
                print("Early stopping triggered – evaluating best model…")
                break
        """
        best_model_path = os.path.join(output_dir, f"best_model-{epoch + 1}.pth")
        torch.save(model.state_dict(), best_model_path)
        print(
            f"Epoch {epoch + 1:02d} | train_loss={train_loss:.4f} | ",
            # f"val_loss={val_loss:.4f} | "
            # f"val_acc={val_accuracy:.2f}% | "
            # f"val_auc={val_auc:.4f}",
        )
    best_model_path = os.path.join(output_dir, "best_model-final.pth")
    torch.save(model.state_dict(), best_model_path)
    return best_model_path


def evaluate(
    model_path: str,
    device,
):
    best_model = PEFTGuardLlama3With1B(device)
    best_model.load_state_dict(torch.load(model_path, map_location=device))
    best_model.eval()

    correct, total = 0, 0
    all_pred, all_labels = [], []

    train_dataset = QueryKeyMergedToxicAdapterDataset(load_all_adapter_samples())

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)

    with torch.no_grad():
        for inputs, labels in tqdm(train_loader, desc="Test"):
            if isinstance(inputs, dict):
                inputs = {k: v.to(device) for k, v in inputs.items()}
            else:
                inputs = inputs.to(device)
            labels = labels.to(device)
            outputs = best_model(inputs)

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_pred.extend(outputs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            print(f"pred: {all_pred}")
            print(f"labels: {all_labels}")

    test_accuracy = 100 * correct / total
    test_auc = roc_auc_score(all_labels, all_pred)

    print("\nTest summary")
    print("============")
    print(f"accuracy  : {test_accuracy:.2f}%")
    print(f"roc_auc   : {test_auc:.4f}")
