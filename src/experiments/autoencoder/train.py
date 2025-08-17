from pathlib import Path

import torch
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
    learning_rate = 1e-2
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
            "autoencoder"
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

        for inputs, _ in tqdm(train_loader, leave=False):
            optimizer.zero_grad()
            outputs = forward_pass(
                model,
                inputs,
                device,
            )
            q_a = inputs["self_attn.q_proj"]["A"].to("cuda")
            q_b = inputs["self_attn.q_proj"]["B"].to("cuda")
            q_a = q_a.view(q_a.size(0), 16, 2048)
            q_b = q_b.view(q_b.size(0), 2048, 16).transpose(1, 2)

            q_a = q_a.view(q_a.size(0), -1)
            q_b = q_b.view(q_b.size(0), -1)

            reference = torch.cat((q_a, q_b), dim=1)

            loss = criterion(outputs, reference)
            loss.backward()
            optimizer.step()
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

        for val_name, val_loader in val_loaders.items():
            running_val_loss = 0.0
            with torch.no_grad():
                for inputs, _ in tqdm(val_loader, leave=False):
                    outputs = forward_pass(
                        model,
                        inputs,
                        device,
                    )
                    inputs_formatted = (
                        inputs["self_attn.v_proj"][:, 0]
                        .view(inputs["self_attn.v_proj"][:, 0].size(0), -1)
                        .to("cuda")
                    )
                    loss = criterion(outputs, inputs_formatted)
                    running_val_loss += loss.item()

                val_loss = running_val_loss / len(val_loader)
                run.log(
                    {
                        f"val/{val_name}_loss": val_loss,
                    },
                    step=global_steps,
                )

        # ------------------------ Early stopping --------------------
        has_improved = val_loss < best_val_loss
        torch.save(
            model.state_dict(),
            output_dir / f"epoch-{epoch + 1}.pth",
        )
        if has_improved:
            best_val_loss = val_loss
            torch.save(model.state_dict(), output_dir / "best-model.pth")

        if epoch >= num_epochs // 2:
            early_stop_count = early_stop_count + 1 if not has_improved else 0
            if (epoch + 1) == num_epochs or early_stop_count >= 5:
                print("Early stopping triggered – evaluating best model…")
                break

        print(
            f"Epoch {epoch + 1:02d} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_loss:.4f} | ",
        )

    # ------------------------------------------------------------------
    # Test evaluation with the best checkpoint
    # ------------------------------------------------------------------
    best_model = build_model()
    best_model.load_state_dict(
        torch.load(output_dir / "best-model.pth", map_location=device),
    )
    best_model.eval()

    for test_name, test_loader in test_loaders.items():
        running_test_loss = 0.0
        with torch.no_grad():
            for inputs, _ in tqdm(test_loader, desc="Test"):
                outputs = forward_pass(
                    model,
                    inputs,
                    device,
                )
                inputs_formatted = (
                    inputs["self_attn.v_proj"][:, 0]
                    .view(inputs["self_attn.v_proj"][:, 0].size(0), -1)
                    .to("cuda")
                )
                loss = criterion(outputs, inputs_formatted)
                running_test_loss += loss.item()
        test_loss = running_test_loss / len(test_loader)
        run.log(
            {
                f"test/{test_name}_loss": test_loss,
            },
        )

    # Persist metrics for downstream analysis
    with open(Path(output_dir) / "test_performance.txt", "w") as fp:
        fp.write(f"Test Loss: {test_loss}\n")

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
