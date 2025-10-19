import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, TypedDict

import torch
import torch.nn.functional as F  # noqa: N812
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from paretune.cluster import wandb_monkey_patch
from paretune.core.adapter_experiments.training_group import ExperimentGroup

# Type alias for wandb run object to avoid linting issues with Any
WandbRun = Any


class StandardMetricMeasurements(TypedDict):
    loss: float
    accuracy: float
    precision: float
    recall: float
    f1: float
    negative_precision: float
    negative_recall: float
    negative_f1: float
    auc: float


def train(
    training_group: ExperimentGroup,
    dataset_name: str,
    model_name: str,
    build_model: Callable,
    train_loader: DataLoader,
    val_loaders: dict[str, DataLoader],
    eval_loaders: dict[str, DataLoader],
    test_loaders: dict[str, DataLoader],
    device: str,
    output_dir: Path,
    config: dict[str, Any],
    gradient_accumulation_steps: int = 1,
    number_of_epochs: int = 20,
) -> None:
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
        T_max=number_of_epochs,
        eta_min=eta_min,
    )

    best_average_val_f1 = 0.0
    early_stop_count = 0
    global_steps = 0

    config = {
        "learning_rate": learning_rate,
        "epochs": number_of_epochs,
        "weight_decay": weight_decay,
        "dataset": dataset_name,
        "model": model_name,
        **config,
    }

    wandb_monkey_patch.monkey_patch_connection_module()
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
        eval_loaders,
        device,
        output_dir,
        number_of_epochs,
        model,
        criterion,
        optimizer,
        scheduler,
        best_average_val_f1,
        early_stop_count,
        global_steps,
        run,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )

    # ------------------------------------------------------------------
    # Test evaluation with the best checkpoint
    # ------------------------------------------------------------------
    best_model = build_model()
    for attempt in range(3):
        try:
            best_model.load_state_dict(
                torch.load(output_dir / "best-model.pth", map_location=device),
            )
            break
        except RuntimeError as e:
            print(f"Load failed (attempt {attempt + 1}/3): {e}")
            time.sleep(5)
    else:
        msg = "Failed to load model after 3 attempts"
        raise RuntimeError(msg)

    test_metric_measurements = evaluate_model_performance(
        test_loaders,
        device,
        best_model,
        criterion,
    )

    log_metrics(test_metric_measurements, "test", run, global_steps)
    save_metrics_to_summary(test_metric_measurements, run)

    best_model_path = output_dir / "best_model-final.pth"
    torch.save(model.state_dict(), best_model_path)
    run.finish()


def train_model(
    train_loader: DataLoader,
    val_loaders: dict[str, DataLoader],
    eval_loaders: dict[str, DataLoader],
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
    gradient_accumulation_steps: int = 1,
) -> int:
    for epoch in tqdm(range(num_epochs), desc="Epoch"):
        model.train()
        running_train_loss = 0.0
        running_count = 0
        optimizer.zero_grad()

        last_step = -1
        for step, (inputs, labels) in enumerate(tqdm(train_loader, leave=False)):
            # Step 1: Forward pass and loss calculation
            loss, output = _forward_pass_and_loss(
                model,
                inputs,
                labels,
                criterion,
                device,
            )
            loss = loss / gradient_accumulation_steps  # ✅ Scale loss

            # Step 2: Backward pass (no optimizer.step() yet)
            loss.backward()

            # Step 3: Accumulate gradients and update
            if (step + 1) % gradient_accumulation_steps == 0:
                optimizer.step()
                optimizer.zero_grad()
                scheduler.step()

            # Step 4: Debug output
            tqdm.write(f"Labels: {labels.tolist()}")
            tqdm.write(f"Output: {output.tolist()}")
            tqdm.write(
                f"Current loss: {loss.item() * gradient_accumulation_steps:.4f}",
            )  # scaled back

            # Step 5: Log training metrics
            _log_training_step(
                run,
                loss.item() * gradient_accumulation_steps,
                global_steps,
            )

            global_steps += 1
            running_train_loss += loss.item() * gradient_accumulation_steps
            running_count += output.size()[0]
            last_step = step

        if (last_step + 1) % gradient_accumulation_steps != 0:
            optimizer.step()
            optimizer.zero_grad()
            scheduler.step()

        # Step 3: Log epoch training loss
        train_loss = running_train_loss / running_count
        _log_training_epoch(run, train_loss, global_steps)
        scheduler.step()

        # ------------------------ Validation ------------------------
        val_dataset_metric_measurements = evaluate_model_performance(
            val_loaders,
            device,
            model,
            criterion,
        )

        log_metrics(
            val_dataset_metric_measurements,
            "val",
            run,
            global_steps,
        )

        all_f1s = [
            measurements["f1"]
            for measurements in val_dataset_metric_measurements.values()
        ]

        eval_dataset_metric_measurements = evaluate_model_performance(
            eval_loaders,
            device,
            model,
            criterion,
        )

        log_metrics(
            eval_dataset_metric_measurements,
            "eval",
            run,
            global_steps,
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
    val_loaders: dict[str, DataLoader],
    device: str,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
) -> dict[str, StandardMetricMeasurements]:
    """Orchestrate validation: inference -> metrics -> logging."""
    model.eval()

    # Step 1: Run inference on all validation sets
    val_results: dict[
        str,
        tuple[list[bool], list[bool], list[float], float, float],
    ] = {}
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
    for val_name, (predictions, labels, scores, loss, accuracy) in val_results.items():
        metrics = calculate_classification_metrics(
            predictions,
            labels,
            scores,
            loss,
            accuracy,
        )
        val_metrics[val_name] = metrics

    return val_metrics


def _run_inference(
    model: torch.nn.Module,
    data_loader: DataLoader,
    criterion: torch.nn.Module,
    device: str,
    desc: str = "Inference",
) -> tuple[list[bool], list[bool], list[float], float, float]:
    """Run model inference and return predictions, labels, loss, and accuracy."""
    all_predictions = []
    all_labels = []
    all_scores = []
    running_loss = 0.0
    correct = 0
    total = 0
    running_count = 0

    with torch.no_grad():
        for inputs, labels in tqdm(data_loader, desc=desc, leave=False):
            if isinstance(inputs, list):
                inputs = batch_lora_dicts(inputs)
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
            if outputs.shape[1] == 1:
                probs = torch.sigmoid(outputs).squeeze()
            else:
                probs = torch.softmax(outputs, dim=1)[
                    :,
                    1,
                ]
            all_scores.extend(probs.cpu().numpy().tolist())
            running_count += labels.size(0)

    avg_loss = running_loss / running_count
    accuracy = correct / total
    return all_predictions, all_labels, all_scores, avg_loss, accuracy


def calculate_classification_metrics(
    predictions: list[bool],
    labels: list[bool],
    scores: list[float],
    loss: float,
    accuracy: float,
) -> StandardMetricMeasurements:
    """Calculate classification metrics from predictions and labels."""
    precision = float(precision_score(labels, predictions, labels=[True, False]))
    recall = float(recall_score(labels, predictions, labels=[True, False]))
    f1 = float(f1_score(labels, predictions, labels=[True, False]))
    auc = float(roc_auc_score(labels, scores))
    negative_precision = float(
        precision_score(labels, predictions, labels=[True, False], pos_label=False),
    )
    negative_recall = float(
        recall_score(labels, predictions, labels=[True, False], pos_label=False),
    )
    negative_f1 = float(
        f1_score(labels, predictions, labels=[True, False], pos_label=False),
    )

    return {
        "loss": loss,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "negative_precision": negative_precision,
        "negative_recall": negative_recall,
        "negative_f1": negative_f1,
        "auc": auc,
    }


def save_metrics_to_summary(
    test_metrics: dict[str, StandardMetricMeasurements],
    run: WandbRun,
) -> None:
    """Log test metrics to wandb."""
    for test_name, metrics in test_metrics.items():
        for metric_name, metric_value in metrics.items():
            run.summary[f"test/{test_name}/{metric_name}"] = metric_value


def log_metrics(
    datasets_metrics: Mapping[str, StandardMetricMeasurements],
    prefix: str,
    run: WandbRun,
    global_steps: int,
) -> None:
    for dataset_name, metrics in datasets_metrics.items():
        log_dict = {
            f"{prefix}/{dataset_name}/{metric_name}": metric_value
            for metric_name, metric_value in metrics.items()
        }
        run.log(log_dict, step=global_steps)


def batch_lora_dicts(
    dicts: list[dict[str, dict[Any, torch.Tensor]]],
) -> dict[str, dict[Any, torch.Tensor]]:
    # assume all dicts have the same keys structure
    batched: dict[str, dict[Any, torch.Tensor]] = {}

    for key in dicts[0].keys():  # iterate over outer str keys
        batched[key] = {}
        for lora_type in dicts[0][key].keys():  # iterate over LoraType keys
            tensors = [d[key][lora_type] for d in dicts]
            batched[key][lora_type] = torch.stack(tensors, dim=0)  # add batch dimension

    return batched


def _forward_pass_and_loss(
    model: torch.nn.Module,
    inputs: torch.Tensor,
    labels: torch.Tensor,
    criterion: torch.nn.Module,
    device: str,
) -> tuple[torch.Tensor, list]:
    """Perform forward pass and compute loss."""
    if isinstance(inputs, list):
        inputs = batch_lora_dicts(inputs)
    outputs = model(inputs)
    labels_one_hot = _one_hot_labels(labels).to(device)
    return criterion(outputs, labels_one_hot), outputs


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
