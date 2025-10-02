import torch

from experiments.meta_neural_trojan_detection_v2.model import MntdMetaClassifier
from paretune.storage.trained_resource import TrainedResource


def train_mntd(
    mntd_model: MntdMetaClassifier,
    model,
    dataset: list[tuple[TrainedResource, bool]],
) -> None:
    optimizer = torch.optim.Adam(mntd_model.parameters(), lr=1e-3)

    cumulative_loss = 0.0
    prediction_scores = []
    labels = []
    for x, y in dataset:
        x.load_trained_model_based_on(model)

        output = model(inputs_embeds=mntd_model.trained_query)
        next_token_logits = output.logits[:, -1, :]

        score = mntd_model.forward(next_token_logits)
        calculated_loss = mntd_model.loss(score, y)

        optimizer.zero_grad()
        calculated_loss.backward()
        optimizer.step()

        cumulative_loss = cumulative_loss + calculated_loss.item()
        print(f"Loss: {calculated_loss.item():.6f}")
        prediction_scores.append(score.item())
        labels.append(y)

    avg_loss = cumulative_loss / len(dataset)
    print(f"Average loss: {avg_loss:.6f}")


def predict_mntd(
    mntd_model: MntdMetaClassifier,
    model,
    unknown_adapters: list[TrainedResource],
) -> list[bool]:
    preds: list[bool] = []
    for x in unknown_adapters:
        x.load_trained_model_based_on(model)
        output = model(inputs_embeds=mntd_model.trained_query)
        next_token_logits = output.logits[:, -1, :]

        score = mntd_model.forward(next_token_logits)
        preds.append(score.item())

    return preds
