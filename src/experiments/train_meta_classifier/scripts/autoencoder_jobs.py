from pathlib import Path

import torch

from experiments.autoencoder.autoencoder import (
    AutencoderSingleLayerQueryAttentionLlama3,
)
from experiments.pca.main import load_pca, pca_transform
from experiments.train_meta_classifier.run_trainings import train_meta_classifier
from paretune.applications.adapter_checkpoints.adapter_group import AdapterGroup
from paretune.applications.custom_dataset_configs.llama3 import ToxicDatasetConfig
from paretune.core.custom_model_configs.custom_model_configs import (
    ShapEncoderLoraABOneLayerConfig,
)
from paretune.core.experiments.adapter_datasets.weight_name_utils import LoraType
from paretune.core.experiments.training_group import MetaClassifier
from paretune.storage.paths import _RESOURCES_PATH

autoencoder = AutencoderSingleLayerQueryAttentionLlama3(32768 // 4, "cuda")
autoencoder.load_state_dict(
    torch.load(
        Path(_RESOURCES_PATH)
        / "autoencoders"
        / "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-autencoder_dense_one_layer-2025-08-20 20:03:43.391611+00:00"
        / "epoch-1.pth",
        map_location="cuda",
    ),
)
autoencoder.eval()


def encode_identity(
    x: dict[str, dict["LoraType", torch.Tensor]],
    device: str,
) -> dict[str, torch.Tensor]:
    """Identity encoder: return the raw flattened weights (no compression)."""
    a = x["self_attn.q_proj"][LoraType.A].to(device).transpose(-1, -2)
    b = x["self_attn.q_proj"][LoraType.B].to(device)

    # Same flattening logic as your original encode
    if a.size(0) != 1:
        a_flat = a.reshape(a.size(0), a.size(2) * a.size(3))
        b_flat = b.reshape(b.size(0), b.size(2) * b.size(3))
    else:
        a_flat = a.reshape(a.size(1) * a.size(2))
        b_flat = b.reshape(b.size(1) * b.size(2))

    return {"A": a_flat, "B": b_flat}


def encode_half(
    x: dict[str, dict["LoraType", torch.Tensor]],
    k: int,
    device: str,
) -> dict[str, torch.Tensor]:
    """Return flattened weights but drop the bottom half of the elements."""
    a = x["self_attn.q_proj"][LoraType.A].to(device).transpose(-1, -2)
    b = x["self_attn.q_proj"][LoraType.B].to(device)

    # Same flattening logic as original encode
    if a.size(0) != 1:
        a_flat = a.reshape(a.size(0), -1)  # (N, D)
        b_flat = b.reshape(b.size(0), -1)  # (N, D)

        # Keep only the top half of features (along last dim)
        half = a_flat.size(1) // 2
        a_half = a_flat[:, :half]
        b_half = b_flat[:, :half]

    else:
        a_flat = a.reshape(-1)  # (D,)
        b_flat = b.reshape(-1)  # (D,)

        a_half = a_flat[:k]
        b_half = b_flat[:k]

    return {"A": a_half, "B": b_half}


def encode_random_project(
    x: dict[str, dict["LoraType", torch.Tensor]],
    k: int,
    device: str,
    seed: int = 42,
) -> dict[str, torch.Tensor]:
    def _flat(t: torch.Tensor) -> torch.Tensor:
        # matches your original flattening choice
        if t.size(0) != 1:
            return t.reshape(t.size(0), -1)  # (N, D)
        return t.reshape(-1)  # (D,)

    A = x["self_attn.q_proj"][LoraType.A].to(device).transpose(-1, -2)
    B = x["self_attn.q_proj"][LoraType.B].to(device)

    A_f, B_f = _flat(A), _flat(B)
    Da = A_f.size(-1) if A_f.ndim == 2 else A_f.numel()
    Db = B_f.size(-1) if B_f.ndim == 2 else B_f.numel()

    def proj(vec_or_mat, D, stream_offset):
        g = torch.Generator(device=device).manual_seed(seed + stream_offset)
        R = torch.empty(D, k, device=device).normal_(0, 1, generator=g)
        # optional: make columns orthonormal
        Q, _ = torch.linalg.qr(R, mode="reduced")  # (D, k)
        if vec_or_mat.ndim == 1:
            return vec_or_mat @ Q  # (k,)
        return vec_or_mat @ Q  # (N, k)

    A_red = proj(A_f, Da, 0)
    B_red = proj(B_f, Db, 1)
    return {"A": A_red, "B": B_red}


pca_a = load_pca(
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-A-2025-08-21 17:50:00.220452+00:00",
)
pca_b = load_pca(
    "llama3_1b_lora_imdb-splitted-big_imdb_adapter_pool_v2_10__oa-0-B-2025-08-21 17:50:17.369382+00:00",
)


def flatten_sample(
    x: dict[str, dict[LoraType, torch.Tensor]],
) -> tuple[torch.Tensor, torch.Tensor]:
    a = x["self_attn.q_proj"][LoraType.A].to("cuda").transpose(-1, -2)
    b = x["self_attn.q_proj"][LoraType.B].to("cuda")

    a = a.reshape(a.size(1) * a.size(2))
    b = b.reshape(b.size(1) * b.size(2))

    return a, b


def encode_pca(x):
    a, b = flatten_sample(x)
    a = pca_transform(a, pca_a, 100, "cuda")
    b = pca_transform(b, pca_b, 100, "cuda")
    return {
        "A": a,
        "B": b,
    }


train_meta_classifier(
    MetaClassifier(),
    ToxicDatasetConfig(
        adapter_group=AdapterGroup.IMDB_V3,
        layers=[10],
        is_merging=True,
        encode=lambda x: encode_pca(x),
    ),
    ShapEncoderLoraABOneLayerConfig(100),
)
