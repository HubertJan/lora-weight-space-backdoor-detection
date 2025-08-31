from __future__ import annotations

import torch

from paretune.storage.paths import get_meta_classifiers_path


def load_weights(
    model: torch.nn.Module,
    meta_classifier: str,
    device: str,
    file_name: str = "best_model-final.pth",
) -> None:
    model.load_state_dict(
        torch.load(
            get_meta_classifiers_path() / meta_classifier / file_name,
            map_location=device,
        ),
    )
