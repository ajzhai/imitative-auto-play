"""Load the fine-tuned DC-AE autoencoders and encode/decode latents.

The world model operates on the **raw** DC-AE latents ``(C, h, w)`` stored by
``data_prep/preprocess_latents.py``; decoding here inverts that.

An autoencoder is identified everywhere by one string: a checkpoint path written by
``autoencoder/train.py`` (the AE family is read from ``ckpt["args"]["model"]``), or a
HuggingFace DC-AE model id for the un-finetuned pretrained weights.
"""

from __future__ import annotations

import os

# Default to offline: the AE config is cached locally, and online mode makes a slow, throttled
# HF Hub round-trip per load to revalidate it. Set before diffusers/huggingface_hub import.
# Override with HF_HUB_OFFLINE=0 (e.g. the first time, to download the DC-AE config).
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import json
from pathlib import Path

import torch
import yaml
from torch import Tensor

from autoencoder.dc_ae import DCAE


def is_hf_model_id(spec: str) -> bool:
    """True when an AE spec names a pretrained HuggingFace model rather than a local
    checkpoint file (e.g. ``mit-han-lab/dc-ae-f32c32-mix-1.0-diffusers``).

    An AE is identified everywhere in this repo by one string (dataset ``meta.json``'s
    ``ae[cam]["checkpoint"]``, the preprocess config, the ``ae_checkpoints`` maps), so
    accepting a hub id in that slot lets a pretrained AE flow through unchanged. The test is
    deliberately narrow — an ``org/name`` pair that is not an existing file and carries no
    checkpoint suffix — so a mistyped path still fails as a missing file, not as a hub lookup.
    """
    if Path(spec).exists() or spec.endswith((".pt", ".pth", ".ckpt", ".safetensors")):
        return False
    parts = spec.strip("/").split("/")
    return len(parts) == 2 and all(parts) and not spec.startswith((".", "~"))


def read_provenance(latents_dir) -> dict:
    """Encode provenance for a preprocess output directory, in ``preprocess.yaml`` shape.

    Returns the source h5, ``image_size``, and the per-camera AE spec
    (``cameras[cam]["checkpoint"]``), so callers read one layout regardless of source.

    ``preprocess.yaml`` — the config the encode actually ran with — is preferred. Datasets
    that lack it fall back to the equivalent fields ``meta.json`` records.
    """
    latents_dir = Path(latents_dir)
    pp_path = latents_dir / "preprocess.yaml"
    if pp_path.exists():
        with open(pp_path) as f:
            return yaml.safe_load(f)

    meta_path = latents_dir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"{latents_dir} has neither preprocess.yaml nor meta.json — "
            f"not a preprocess output directory."
        )
    with open(meta_path) as f:
        meta = json.load(f)
    ae = meta.get("ae") or {}
    if not ae:
        raise KeyError(
            f"{meta_path} has no 'ae' block, so the per-camera autoencoders cannot be "
            f"recovered; write a preprocess.yaml into {latents_dir} instead."
        )
    print(f"[ae_io] {latents_dir.name}: no preprocess.yaml — using meta.json provenance", flush=True)
    return {
        "source": meta["source"],
        "image_size": meta.get("image_size", 224),
        "cameras": {cam: {"checkpoint": info["checkpoint"]} for cam, info in ae.items()},
    }


class _AE:
    """A loaded autoencoder tagged with its family, for decoding."""

    def __init__(self, model, ae_type: str) -> None:
        self.model = model
        self.ae_type = ae_type


def load_ae(checkpoint: str, device: torch.device) -> _AE:
    """Rebuild an autoencoder on ``device`` in eval mode.

    ``checkpoint`` is either a checkpoint path from ``autoencoder/train.py`` — weights come from
    the checkpoint (no pretrained download) — or a HuggingFace DC-AE model id (see
    :func:`is_hf_model_id`), which loads those pretrained weights straight from the hub cache.
    """
    if is_hf_model_id(checkpoint):
        # Pretrained DC-AE (no finetuning checkpoint). Read from the HF cache;
        # HF_HUB_OFFLINE=1 is the default here, so set HF_HUB_OFFLINE=0 to fetch
        # a model that has not been downloaded yet.
        model = DCAE(dc_ae_model=checkpoint, pretrained=True)
        return _AE(model.eval().to(device), "dc_ae")
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    a = ckpt["args"]
    ae_type = a["model"]
    if ae_type == "dc_ae":
        model = DCAE(dc_ae_model=a["dc_ae_model"], pretrained=False)
    else:
        raise NotImplementedError(
            f"Unsupported AE model {ae_type!r} in {checkpoint}. Supported: 'dc_ae'."
        )
    model.load_state_dict(ckpt["model"])
    return _AE(model.eval().to(device), ae_type)


@torch.no_grad()
def encode_latents(ae: _AE, imgs01: Tensor) -> Tensor:
    """Encode ``[0,1]`` RGB images ``(..., 3, H, W)`` to raw latents ``(..., C, h, w)``.

    Inverse of :func:`decode_latents`; mirrors ``_Encoder.encode`` in
    ``data_prep/preprocess_latents.py`` so the latents match the stored ones. Leading dims
    are preserved.
    """
    lead = imgs01.shape[:-3]
    flat = imgs01.reshape(-1, *imgs01.shape[-3:])
    if ae.ae_type != "dc_ae":
        raise NotImplementedError(ae.ae_type)
    latent = ae.model.dc_ae.encode(flat * 2.0 - 1.0).latent  # [0,1] -> [-1,1]
    return latent.reshape(*lead, *latent.shape[-3:])


@torch.no_grad()
def decode_latents(ae: _AE, latents: Tensor) -> Tensor:
    """Decode raw latents ``(..., C, h, w)`` to ``[0,1]`` RGB images.

    Leading dims are preserved: returns ``(..., 3, Hs, Ws)``.
    """
    lead = latents.shape[:-3]
    flat = latents.reshape(-1, *latents.shape[-3:])
    if ae.ae_type != "dc_ae":
        raise NotImplementedError(ae.ae_type)
    img = ae.model.dc_ae.decode(flat).sample  # [-1, 1]
    img = (img * 0.5 + 0.5).clamp(0.0, 1.0)
    return img.reshape(*lead, *img.shape[-3:])
