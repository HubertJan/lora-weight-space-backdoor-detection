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

# Type alias for wandb run object to avoid linting issues with Any
WandbRun = Any


def train(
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
    global_steps = train_model(
        train_loader,
        val_loaders,
        device,
        output_dir,
        num_epochs,
        model,
        criterion,
        optimizer,
        scheduler,
        best_average_val_f1,
        early_stop_count,
        global_steps,
        run,
    )

    # ------------------------------------------------------------------
    # Test evaluation with the best checkpoint
    # ------------------------------------------------------------------
    best_model = build_model()
    best_model.load_state_dict(
        torch.load(output_dir / "best-model.pth", map_location=device),
    )
    evaluate_model_performance(
        test_loaders,
        device,
        model,
        criterion,
        global_steps,
        run,
        best_model,
    )

    best_model_path = output_dir / "best_model-final.pth"
    torch.save(model.state_dict(), best_model_path)
    run.finish()


def train_model(
    train_loader: DataLoader,
    val_loaders: dict[str, DataLoader],
    device: str,
    output_dir: Path,
    num_epochs: int,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    best_average_val_f1: float,
    early_stop_count: int,
    global_steps: int,
    run: WandbRun,
) -> int:
    for epoch in tqdm(range(num_epochs), desc="Epoch"):
        model.train()
        running_train_loss = 0.0

        for inputs, labels in tqdm(train_loader, leave=False):
            # Step 1: Forward pass and loss calculation
            loss = _forward_pass_and_loss(model, inputs, labels, criterion, device)

            # Step 2: Backward pass and optimization
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Step 3: Debug output (could be moved to separate logging function)
            tqdm.write(f"Labels: {labels.tolist()}")
            tqdm.write(f"Output: {model(inputs).tolist()}")
            tqdm.write(f"Current loss: {loss.item()}")

            # Step 4: Log training metrics
            _log_training_step(run, loss.item(), global_steps)

            global_steps += 1
            running_train_loss += loss.item()

        # Step 3: Log epoch training loss
        train_loss = running_train_loss / len(train_loader)
        _log_training_epoch(run, train_loss, global_steps)
        scheduler.step()

        # ------------------------ Validation ------------------------
        all_f1s = validate_model_performance(
            val_loaders,
            device,
            model,
            criterion,
            global_steps,
            run,
        )

        # ------------------------ Early stopping and checkpointing ----------
        average_val_f1 = sum(all_f1s) / len(all_f1s)
        has_improved = _save_checkpoint_if_improved(
            model,
            average_val_f1,
            best_average_val_f1,
            output_dir,
            epoch,
        )
        if has_improved:
            best_average_val_f1 = average_val_f1

        if _should_early_stop(epoch, num_epochs, early_stop_count):
            print("Early stopping triggered - evaluating best model...")
            break

        early_stop_count = early_stop_count + 1 if not has_improved else 0

        print(
            f"Epoch {epoch + 1:02d} | train_loss={train_loss:.4f} | ",
        )

    return global_steps


def evaluate_model_performance(
    test_loaders: dict[str, DataLoader],
    device: str,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    global_steps: int,
    run: WandbRun,
    best_model: torch.nn.Module,
) -> None:
    """Orchestrate test evaluation: inference -> metrics -> logging."""
    best_model.eval()

    # Step 1: Run inference on all test sets
    test_results = {}
    for test_name, test_loader in test_loaders.items():
        test_results[test_name] = _run_inference(
            model,
            test_loader,
            criterion,
            device,
            desc="Test",
        )

    # Step 2: Calculate metrics for each test set
    test_metrics = {}
    for test_name, (predictions, labels, loss, accuracy) in test_results.items():
        test_metrics[test_name] = _calculate_classification_metrics(
            predictions,
            labels,
            loss,
            accuracy,
        )

    # Step 3: Log all metrics
    _log_test_metrics(test_metrics, run, global_steps)


def validate_model_performance(
    val_loaders: dict[str, DataLoader],
    device: str,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    global_steps: int,
    run: WandbRun,
) -> list[float]:
    """Orchestrate validation: inference -> metrics -> logging."""
    model.eval()

    # Step 1: Run inference on all validation sets
    val_results = {}
    for val_name, val_loader in val_loaders.items():
        val_results[val_name] = _run_inference(
            model,
            val_loader,
            criterion,
            device,
            desc="Validation",
        )

    # Step 2: Calculate metrics for each validation set
    val_metrics = {}
    all_f1s = []
    for val_name, (predictions, labels, loss, accuracy) in val_results.items():
        metrics = _calculate_classification_metrics(
            predictions,
            labels,
            loss,
            accuracy,
        )
        val_metrics[val_name] = metrics
        all_f1s.append(metrics["f1"])

    # Step 3: Log all metrics
    _log_validation_metrics(val_metrics, run, global_steps)

    return all_f1s


def _run_inference(
    model: torch.nn.Module,
    data_loader: DataLoader,
    criterion: torch.nn.Module,
    device: str,
    desc: str = "Inference",
) -> tuple[list[bool], list[bool], float, float]:
    """Run model inference and return predictions, labels, loss, and accuracy."""
    all_predictions = []
    all_labels = []
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc=desc, leave=False):
            outputs = model(inputs)
            labels_one_hot = _one_hot_labels(labels).to(device)
            loss = criterion(outputs, labels_one_hot)
            running_loss += loss.item()

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            labels_on_device = labels.to(device)
            correct += (predicted == labels_on_device).sum().item()

            all_predictions.extend([bool(i) for i in predicted.cpu().numpy()])
            all_labels.extend([bool(i) for i in labels.cpu().numpy()])

    avg_loss = running_loss / len(data_loader)
    accuracy = correct / total
    return all_predictions, all_labels, avg_loss, accuracy


def _calculate_classification_metrics(
    predictions: list[bool],
    labels: list[bool],
    loss: float,
    accuracy: float,
) -> dict[str, float]:
    """Calculate classification metrics from predictions and labels."""
    precision = float(precision_score(labels, predictions, labels=[True, False]))
    recall = float(recall_score(labels, predictions, labels=[True, False]))
    f1 = float(f1_score(labels, predictions, labels=[True, False]))

    return {
        "loss": loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _log_test_metrics(
    test_metrics: dict[str, dict[str, float]],
    run: WandbRun,
    global_steps: int,
) -> None:
    """Log test metrics to wandb."""
    for test_name, metrics in test_metrics.items():
        # Log current step metrics
        log_dict = {
            f"test/{test_name}_{metric_name}": metric_value
            for metric_name, metric_value in metrics.items()
        }
        run.log(log_dict, step=global_steps)

        # Update summary
        for metric_name, metric_value in metrics.items():
            run.summary[f"test/{test_name}_{metric_name}"] = metric_value


def _log_validation_metrics(
    val_metrics: dict[str, dict[str, float]],
    run: WandbRun,
    global_steps: int,
) -> None:
    """Log validation metrics to wandb."""
    for val_name, metrics in val_metrics.items():
        log_dict = {
            f"val/{val_name}_{metric_name}": metric_value
            for metric_name, metric_value in metrics.items()
        }
        run.log(log_dict, step=global_steps)


def _forward_pass_and_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    criterion: torch.nn.Module,
    device: str,
) -> torch.Tensor:
    """Perform forward pass and compute loss."""
    outputs = model(inputs)
    labels_one_hot = _one_hot_labels(labels).to(device)
    return criterion(outputs, labels_one_hot)


def _log_training_step(run: WandbRun, loss: float, global_steps: int) -> None:
    """Log training step metrics."""
    run.log(
        {
            "train/step_loss": loss,
        },
        step=global_steps,
    )


def _log_training_epoch(run: WandbRun, train_loss: float, global_steps: int) -> None:
    """Log training epoch metrics."""
    run.log(
        {
            "train/loss": train_loss,
        },
        step=global_steps,
    )


def _save_checkpoint_if_improved(
    model: torch.nn.Module,
    current_f1: float,
    best_f1: float,
    output_dir: Path,
    epoch: int,
) -> bool:
    """Save model checkpoints and return whether performance improved."""
    # Always save epoch checkpoint
    torch.save(
        model.state_dict(),
        output_dir / f"epoch-{epoch + 1}.pth",
    )

    # Save best model if improved
    has_improved = current_f1 >= best_f1
    if has_improved:
        torch.save(model.state_dict(), output_dir / "best-model.pth")

    return has_improved


def _should_early_stop(
    epoch: int,
    num_epochs: int,
    early_stop_count: int,
) -> bool:
    """Determine if early stopping should be triggered."""
    EARLY_STOP_PATIENCE = 5

    if epoch < num_epochs // 2:
        return False

    return (epoch + 1) == num_epochs or early_stop_count >= EARLY_STOP_PATIENCE


def _one_hot_labels(labels: torch.Tensor) -> torch.Tensor:
    return F.one_hot(labels.to(torch.long), num_classes=2).float()
