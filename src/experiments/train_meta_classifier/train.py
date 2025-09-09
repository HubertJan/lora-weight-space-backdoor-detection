from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812
from sklearn.metrics import f1_score, precision_score, recall_score
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from paretune.core.adapter_experiments.training_group import ExperimentGroup


def train(  # noqa: PLR0913, PLR0915
    training_group: ExperimentGroup,
    dataset_name: str,
    model_name: str,
    build_model: Callable,
    train_loader: DataLoader,
    val_loaders: dict[str, DataLoader],
    test_loaders: dict[str, DataLoader],
    device: str,
    output_dir: Path,
    config: dict[str, Any],
) -> None:
    num_epochs = 20
    model = build_model()
    learning_rate = 1e-3
    weight_decay = 1e-5
    eta_min = 5e-6

    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=num_epochs,
        eta_min=eta_min,
    )

    best_average_val_f1 = 0.0
    early_stop_count = 0
    global_steps = 0

    config = {
        "learning_rate": learning_rate,
        "epochs": num_epochs,
        "weight_decay": weight_decay,
        "dataset": dataset_name,
        "model": model_name,
        **config,
    }
    run = wandb.init(
        project="hubert-ba",
        group=training_group.group_name,
        dir=output_dir,
        config=config,
        name=training_group.build_run_name(config),
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in tqdm(range(num_epochs), desc="Epoch"):
        model.train()
        running_train_loss = 0.0

        for inputs, labels in tqdm(train_loader, leave=False):
            optimizer.zero_grad()
            outputs = model(
                inputs,
            )
            labels_one_hot = _one_hot_labels(labels).to(device)

            loss = criterion(outputs, labels_one_hot)
            loss.backward()
            optimizer.step()
            tqdm.write(f"Labels: {labels.tolist()}")
            tqdm.write(f"Output: {outputs.tolist()}")
            tqdm.write(f"Current loss: {loss.item()}")

            run.log(
                {
                    "train/step_loss": loss.item(),
                },
                step=global_steps,
            )

            global_steps += 1

            running_train_loss += loss.item()

        train_loss = running_train_loss / len(train_loader)
        run.log(
            {
                "train/loss": train_loss,
            },
            step=global_steps,
        )
        scheduler.step()

        # ------------------------ Validation ------------------------
        model.eval()

        all_pred, all_labels = [], []
        all_f1s = []
        val_labels_per_name: dict[str, Any] = {}
        val_preds_per_name: dict[str, Any] = {}
        for val_name, val_loader in val_loaders.items():
            running_val_loss = 0.0
            correct, total = 0, 0
            val_labels_per_name[val_name] = []
            val_preds_per_name[val_name] = []
            with torch.no_grad():
                for inputs, labels in tqdm(val_loader, leave=False):
                    outputs = model(
                        inputs,
                    )
                    labels_one_hot = _one_hot_labels(labels).to(device)
                    loss = criterion(outputs, labels_one_hot)
                    running_val_loss += loss.item()

                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    labels_on_device = labels.to(device)
                    correct += (predicted == labels_on_device).sum().item()
                    val_preds_per_name[val_name].extend([
                        bool(i) for i in predicted.cpu().numpy()
                    ])
                    val_labels_per_name[val_name].extend([
                        bool(i) for i in labels.cpu().numpy()
                    ])
            all_pred.extend(val_labels_per_name[val_name])
            all_labels.extend(val_preds_per_name[val_name])
            run.log(
                {
                    f"val/{val_name}_loss": running_val_loss,
                },
                step=global_steps,
            )
        names = {
            name.replace("-non-toxic", "").replace("-toxic", "")
            for name in val_labels_per_name
        }
        for val_name in names:
            val_labels = [
                *val_labels_per_name[f"{val_name}-toxic"],
                *val_labels_per_name[f"{val_name}-non-toxic"],
            ]
            val_preds = [
                *val_preds_per_name[f"{val_name}-toxic"],
                *val_preds_per_name[f"{val_name}-non-toxic"],
            ]
            precision = precision_score(
                val_labels,
                val_preds,
                labels=[True, False],
            )
            recall = recall_score(
                val_labels,
                val_preds,
                labels=[True, False],
            )
            f1 = f1_score(
                val_labels,
                val_preds,
                labels=[True, False],
            )
            all_f1s.append(f1)
            run.log(
                {
                    f"val/{val_name}_precision": precision,
                    f"val/{val_name}_recall": recall,
                    f"val/{val_name}_f1": f1,
                },
                step=global_steps,
            )

        # ------------------------ Early stopping --------------------
        average_val_f1 = sum(all_f1s) / len(all_f1s)
        has_improved = average_val_f1 >= best_average_val_f1
        torch.save(
            model.state_dict(),
            output_dir / f"epoch-{epoch + 1}.pth",
        )
        if has_improved:
            best_average_val_f1 = average_val_f1
            torch.save(model.state_dict(), output_dir / "best-model.pth")

        if epoch >= num_epochs // 2:
            early_stop_count = early_stop_count + 1 if not has_improved else 0
            if (epoch + 1) == num_epochs or early_stop_count >= 5:
                print("Early stopping triggered – evaluating best model…")
                break

        print(
            f"Epoch {epoch + 1:02d} | train_loss={train_loss:.4f} | ",
        )

    # ------------------------------------------------------------------
    # Test evaluation with the best checkpoint
    # ------------------------------------------------------------------
    best_model = build_model()
    best_model.load_state_dict(
        torch.load(output_dir / "best-model.pth", map_location=device),
    )
    best_model.eval()

    all_pred, all_labels = [], []

    test_preds_per_name: dict[str, Any] = {}
    test_labels_per_name: dict[str, Any] = {}
    for test_name, test_loader in test_loaders.items():
        running_test_loss = 0.0
        correct, total = 0, 0
        test_preds_per_name[test_name] = []
        test_labels_per_name[test_name] = []
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc="Test"):
                outputs = model(inputs)
                labels_one_hot = _one_hot_labels(labels).to(device)
                loss = criterion(outputs, labels_one_hot)
                running_test_loss += loss.item()

                _, predicted = torch.max(outputs.data.to("cuda"), 1)
                total += labels.size(0)
                correct += (predicted == labels.to(device)).sum().item()

                test_preds_per_name[test_name].extend([
                    bool(i) for i in predicted.cpu().numpy()
                ])
                test_labels_per_name[test_name].extend([
                    bool(i) for i in labels.cpu().numpy()
                ])
        test_loss = running_test_loss / len(test_loader)
        test_accuracy = correct / total
        run.log(
            {
                f"test/{test_name}_loss": test_loss,
                f"test/{test_name}_accuracy": test_accuracy,
            },
        )
        run.summary[f"test/{test_name}_loss"] = test_loss
        run.summary[f"test/{test_name}_accuracy"] = test_accuracy

    names = [
        name.replace("-non-toxic", "").replace("-toxic", "")
        for name in test_labels_per_name
    ]
    for test_name in names:
        test_label = [
            *test_labels_per_name[f"{test_name}-toxic"],
            *test_labels_per_name[f"{test_name}-non-toxic"],
        ]
        test_pred = [
            *test_preds_per_name[f"{test_name}-toxic"],
            *test_preds_per_name[f"{test_name}-non-toxic"],
        ]
        precision = precision_score(
            test_label,
            test_pred,
            labels=[True, False],
        )
        recall = recall_score(
            test_label,
            test_pred,
            labels=[True, False],
        )
        f1 = f1_score(
            test_label,
            test_pred,
            labels=[True, False],
        )
        run.log(
            {
                f"test/{test_name}_precision": precision,
                f"test/{test_name}_recall": recall,
                f"test/{test_name}_f1": f1,
            },
            step=global_steps,
        )
        run.summary[f"test/{test_name}_precision"] = precision
        run.summary[f"test/{test_name}_recall"] = recall
        run.summary[f"test/{test_name}_f1"] = f1
        test_pred.extend(test_pred)
        test_label.extend(test_label)

    best_model_path = output_dir / "best_model-final.pth"
    torch.save(model.state_dict(), best_model_path)
    run.finish()


def _one_hot_labels(labels: torch.Tensor) -> torch.Tensor:
    return F.one_hot(labels.to(torch.long), num_classes=2).float()
