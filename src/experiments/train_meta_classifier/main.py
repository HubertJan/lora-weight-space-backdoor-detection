from datetime import UTC, datetime
from pathlib import Path

import torch
import torch.nn.functional as F  # noqa: N812
from sklearn.metrics import roc_auc_score
from submitit import Job
from torch import optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import wandb
from experiments.train_meta_classifier.adapter_pool import (
    load_all_imdb_adapter_pool_v2_samples,
    load_all_imdb_adapter_pool_v3_samples,
    load_easy_imdb_samples,
)
from experiments.train_meta_classifier.dense_classifier import (
    ClassifierDenseOnlyQVAttentionLlama3With1B,
)
from experiments.train_meta_classifier.matrix_dataset import (
    Llama3MatrixDataset,
    MatrixDataset,
    balanced_split,
)
from experiments.train_meta_classifier.peftguard import (
    PEFTGuard_llama2_7b,
    PEFTGuard_llama3_8b,
    PEFTGuardLlama3With1B,
    PEFTGuardLlama3With1BAllProjections,
)
from experiments.train_meta_classifier.query_key_merged_toxic_adapter_dataset import (
    MergedToxicAdapterDataset,
    QueryKeyMergedToxicAdapterDataset,
)
from paretune.cluster.submitit_executor import (
    constrain_to_only_a100_80gb_gpu,
    setup_gpu_clustor_executor,
)


def run_as_job() -> Job:
    executor = setup_gpu_clustor_executor()
    constrain_to_only_a100_80gb_gpu(executor)
    return executor.submit(main)


CLASSIFIER_TYPE = ""
LORA2_DATASET = "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/datasets--Vincent-HKUSTGZ--PADBench/snapshots/a56089099ac437b2d2d8b668673bf6a61e7e5f50/llama2_7b_toxic_backdoors_alpaca_rank256_qv"
LORA2_R16__DATASET = "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/datasets--Vincent-HKUSTGZ--PADBench/snapshots/a56089099ac437b2d2d8b668673bf6a61e7e5f50/llama2_7b_toxic_backdoors_hard_rank16_qv"
LLAMA3_DATASET = "/sc/home/hubert.tomaszczak/.cache/huggingface/hub/datasets--Vincent-HKUSTGZ--PADBench/snapshots/a56089099ac437b2d2d8b668673bf6a61e7e5f50/llama3_8b_toxic_backdoors_hard_rank256_qv"


def main() -> None:
    print("Start Main")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    current_timestamp = datetime.now(tz=UTC)

    output_dir = Path("./") / "outputs" / f"output-{current_timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    if CLASSIFIER_TYPE == "LLAMA3":
        dataset_name = "llama3_toxic_imdb"
        model_name = "llama3_1b"
        dataset = QueryKeyMergedToxicAdapterDataset(
            load_all_imdb_adapter_pool_v2_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )

        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)
    elif CLASSIFIER_TYPE == "LLAMA3_v3":
        dataset_name = "llama3_toxic_imdb_v3"
        model_name = "llama3_1b"
        dataset = QueryKeyMergedToxicAdapterDataset(
            load_all_imdb_adapter_pool_v3_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )

        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)
    elif CLASSIFIER_TYPE == "LLAMA3_simple":
        dataset_name = "llama3_toxic_imdb_simple"
        model_name = "llama3_1b"
        dataset = QueryKeyMergedToxicAdapterDataset(
            load_easy_imdb_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )

        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)
    elif CLASSIFIER_TYPE == "LLAMA3_8b":
        dataset_name = "llama3_8b_toxic_backdoors_hard_rank256_qv"
        model_name = "llama3_8b"
        train_dataset = Llama3MatrixDataset([LLAMA3_DATASET])  # TODO: Proper split
        test_dataset = Llama3MatrixDataset([LLAMA3_DATASET])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)
        train_loader = DataLoader(train_subset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)
    elif CLASSIFIER_TYPE == "LLAMA3_1b_all_simple":
        dataset_name = "llama3_1b_all_simple_imdb"
        model_name = "llama3_1b"
        dataset = MergedToxicAdapterDataset(
            load_all_imdb_adapter_pool_v3_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )

        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)
    elif CLASSIFIER_TYPE == "LLAMA3_1b_all_simple_dense":
        dataset_name = "llama3_1b_all_simple_imdb_dense"
        model_name = "llama3_1b"
        dataset = MergedToxicAdapterDataset(
            load_all_imdb_adapter_pool_v3_samples(),
        )
        train_dataset, val_dataset, test_dataset = torch.utils.data.random_split(
            dataset,
            [0.8, 0.1, 0.1],
            torch.Generator().manual_seed(42),
        )

        train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)

    elif CLASSIFIER_TYPE == "LLAMA2":
        dataset_name = "llama2_7b_toxic_backdoors_alpaca_rank256_qv"
        model_name = "llama2_7b"
        train_dataset = MatrixDataset([LORA2_DATASET])  # TODO: Proper split
        test_dataset = MatrixDataset([LORA2_DATASET])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)
        train_loader = DataLoader(train_subset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)
    elif CLASSIFIER_TYPE == "LLAMA2_r16":
        dataset_name = "llama2_7b_toxic_backdoors_hard_rank16_qv"
        model_name = "llama2_7b"
        train_dataset = MatrixDataset([LORA2_DATASET])  # TODO: Proper split
        test_dataset = MatrixDataset([LORA2_DATASET])
        train_subset, val_subset = balanced_split(ds=train_dataset, val_ratio=0.1)
        train_loader = DataLoader(train_subset, batch_size=4, shuffle=True)
        val_loader = DataLoader(val_subset, batch_size=4, shuffle=True)
        test_loader = DataLoader(test_dataset, batch_size=4, shuffle=True)
    else:
        msg = "No valid dataset selected"
        raise RuntimeError(msg)

    if CLASSIFIER_TYPE in {"LLAMA3", "LLAMA3_v3", "LLAMA3_simple"}:

        def build_model() -> torch.Module:
            return PEFTGuardLlama3With1B(device)

    elif CLASSIFIER_TYPE in {"LLAMA3_8b"}:

        def build_model() -> torch.Module:
            return PEFTGuard_llama3_8b(device)

    elif CLASSIFIER_TYPE in {"LLAMA2", "LLAMA2_r16"}:

        def build_model() -> torch.Module:
            return PEFTGuard_llama2_7b(device)

    elif CLASSIFIER_TYPE == "LLAMA3_1b_all_simple":

        def build_model() -> torch.Module:
            return PEFTGuardLlama3With1BAllProjections(device)

    elif CLASSIFIER_TYPE == "LLAMA3_1b_all_simple_dense":

        def build_model() -> torch.Module:
            return ClassifierDenseOnlyQVAttentionLlama3With1B(device)

    else:
        msg = "No valid model selected"
        raise RuntimeError(msg)

    train(
        dataset_name,
        model_name,
        build_model,
        train_loader,
        val_loader,
        test_loader,
        device,
        output_dir,
    )


def train(
    dataset_name: str,
    model_name: str,
    build_model: callable,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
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

    print("Try Wandb")
    run = wandb.init(
        project="hubert-ba",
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
        running_val_loss = 0.0
        correct, total = 0, 0
        all_pred, all_labels = [], []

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
                labels = labels.to(device)
                correct += (predicted == labels).sum().item()

                all_pred.extend(outputs[:, 1].cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss = running_val_loss / len(val_loader)
        run.log(
            {
                "val/loss": val_loss,
            },
            step=global_steps,
        )
        val_accuracy = 100 * correct / total
        val_auc = roc_auc_score(all_labels, all_pred)
        run.log(
            {
                "val/accuracy": val_accuracy,
                "val/auc": val_auc,
            },
            step=global_steps,
        )

        # ------------------------ Early stopping --------------------
        has_improved = val_loss < best_val_loss and val_accuracy >= best_val_accuracy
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

    running_test_loss = 0.0
    correct, total = 0, 0
    all_pred, all_labels = [], []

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

            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_pred.extend(outputs[:, 1].cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    test_loss = running_test_loss / len(test_loader)
    test_accuracy = 100 * correct / total
    test_auc = roc_auc_score(all_labels, all_pred)

    run.log(
        {
            "test/loss": test_loss,
            "test/accuracy": test_accuracy,
            "test/auc": test_auc,
        },
    )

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


def forward_pass(
    model,
    inputs: dict[any, torch.Tensor] | torch.Tensor,
    device: torch.dtype,
) -> tuple:
    if isinstance(inputs, dict):
        inputs = {k: v.to(device) for k, v in inputs.items()}
    else:
        inputs = inputs.to(device)

    return model(inputs)


def _one_hot_labels(labels: torch.Tensor) -> torch.Tensor:
    return F.one_hot(labels, num_classes=2).float().squeeze(1)


# if __name__ == "__main__" and False:
#     main()
