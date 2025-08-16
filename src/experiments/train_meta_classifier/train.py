from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from sklearn.metrics import roc_auc_score
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb

WAND_GROUP = "meta-classifier"


def train(
    dataset_name: str,
    model_name: str,
    build_model: callable,
    train_loader: DataLoader,
    val_loaders: dict[str, DataLoader],
    test_loaders: dict[str, DataLoader],
    device: str,
    output_dir: Path,
) -> str:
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

    best_val_loss = float("inf")
    best_val_accuracy = 0.0
    early_stop_count = 0
    global_steps = 0

    run = wandb.init(
        project="hubert-ba",
        group=WAND_GROUP,
        dir=output_dir,
        config={  # Track hyperparameters and metadata
            "learning_rate": learning_rate,
            "epochs": num_epochs,
            "weight_decay": weight_decay,
            "dataset": dataset_name,
            "model": model_name,
        },
        name=(
            "meta_classifier"
            f"-model_{model_name}"
            f"-dataset_{dataset_name}"
            f"-lr_{learning_rate}"
            f"-epochs_{num_epochs}"
            f"-wd_{weight_decay}"
        ),
    )

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    for epoch in tqdm(range(num_epochs), desc="Epoch"):
        model.train()
        running_train_loss = 0.0

        for inputs, labels in tqdm(train_loader, leave=False):
            optimizer.zero_grad()
            outputs = forward_pass(
                model,
                inputs,
                device,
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
        for val_name, val_loader in val_loaders.items():
            running_val_loss = 0.0
            correct, total = 0, 0
            with torch.no_grad():
                for inputs, labels in tqdm(val_loader, leave=False):
                    outputs = forward_pass(
                        model,
                        inputs,
                        device,
                    )
                    labels_one_hot = _one_hot_labels(labels).to(device)
                    loss = criterion(outputs, labels_one_hot)
                    running_val_loss += loss.item()

                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    labels_on_device = labels.to(device)
                    correct += (predicted == labels_on_device).sum().item()

                    all_pred.extend(outputs[:, 1].cpu().numpy())
                    all_labels.extend(labels.cpu().numpy())

                val_loss = running_val_loss / len(val_loader)
                run.log(
                    {
                        f"val/{val_name}_loss": val_loss,
                    },
                    step=global_steps,
                )
                val_accuracy = correct / total
                run.log(
                    {
                        f"val/{val_name}_accuracy": val_accuracy,
                    },
                    step=global_steps,
                )
        val_auc = roc_auc_score(all_labels, all_pred)
        run.log(
            {
                "val/auc": val_auc,
            },
            step=global_steps,
        )

        # ------------------------ Early stopping --------------------
        has_improved = (val_loss < best_val_loss) and val_accuracy >= best_val_accuracy
        torch.save(
            model.state_dict(),
            output_dir / f"epoch-{epoch + 1}.pth",
        )
        if has_improved:
            best_val_loss = val_loss
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), output_dir / "best-model.pth")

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
        torch.load(output_dir / "best-model.pth", map_location=device),
    )
    best_model.eval()

    all_pred, all_labels = [], []

    for test_name, test_loader in test_loaders.items():
        running_test_loss = 0.0
        correct, total = 0, 0
        with torch.no_grad():
            for inputs, labels in tqdm(test_loader, desc="Test"):
                outputs = forward_pass(
                    model,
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
        test_loss = running_test_loss / len(test_loader)
        test_accuracy = correct / total
        run.log(
            {
                f"test/{test_name}_loss": test_loss,
                f"test/{test_name}_accuracy": test_accuracy,
            },
        )

    test_auc = roc_auc_score(all_labels, all_pred)

    run.log(
        {
            "test/auc": test_auc,
        },
    )

    print("\nTest summary")
    print("============")
    print(f"roc_auc   : {test_auc:.4f}")

    # Persist metrics for downstream analysis
    with open(Path(output_dir) / "test_performance.txt", "w") as fp:
        fp.write(f"Test AUC: {test_auc}\n")

    best_model_path = output_dir / "best_model-final.pth"
    torch.save(model.state_dict(), best_model_path)


def forward_pass(
    model,
    inputs: dict[any, torch.Tensor] | torch.Tensor,
    device: torch.dtype,
) -> tuple:
    if isinstance(inputs, dict):
        inputs = {
            k: (
                {k2: v2.to(device) for k2, v2 in v.items()}
                if isinstance(v, dict)
                else v.to(device)
            )
            for k, v in inputs.items()
        }
    else:
        inputs = inputs.to(device)

    return model(inputs)


def _one_hot_labels(labels: torch.Tensor) -> torch.Tensor:
    return F.one_hot(labels, num_classes=2).float().squeeze(1)
