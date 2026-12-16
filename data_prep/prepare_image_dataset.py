#!/usr/bin/env python3
"""Index a recorded HDF5 for image-observation training — no autoencoder, no GPU.

``data.obs_mode: image`` reads camera frames straight out of the source h5, so it needs no DC-AE
latents. It does still locate frames through a preprocess-style directory: the episode index
(``meta.json``), the proprio/action streams (``state/*.npy``), their normalization statistics
(``stats.json``) and per-frame capture times (``timestamps.npy``). ``data_prep/preprocess_latents.py``
produces all of that as a side effect of encoding — which costs a trained AE, a GPU and hours.
This script writes the same directory *without* the ``latents/`` part, in seconds.

    python data_prep/prepare_image_dataset.py \
        --h5 data/converted_h5/<dataset>/<file>.h5 \
        --output data/wm_latents/<name>

The result is a normal mixture-config ``path``. A directory made this way carries no ``latents/``
and no ``ae`` section, so it works with ``obs_mode: image`` only — a latent run pointed at it fails
with a missing-file error rather than training on nothing.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")  # before h5py: NFS has no locking

import h5py
import numpy as np


def _decode(values) -> list:
    return [v.decode() if isinstance(v, (bytes, bytearray)) else str(v) for v in values]


def main() -> None:
    ap = argparse.ArgumentParser(description="Index an h5 for image-observation BC training.")
    ap.add_argument("--h5", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--cameras", nargs="*", default=None,
                    help="camera order (default: the h5's own 'cameras' attribute)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    h5_path, out = Path(args.h5), Path(args.output)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"{out} already exists (pass --overwrite to rebuild).")
    (out / "state").mkdir(parents=True, exist_ok=True)

    with h5py.File(h5_path, "r") as h5:
        attrs = dict(h5.attrs)
        cameras = list(args.cameras or _decode(attrs.get("cameras", list(h5["cameras"].keys()))))
        missing = [c for c in cameras if f"cameras/{c}" not in h5]
        if missing:
            raise SystemExit(f"cameras {missing} not in {h5_path}; have "
                             f"{sorted(h5['cameras'].keys())}")
        n_frames = int(h5[f"cameras/{cameras[0]}"].shape[0])
        for c in cameras:
            rows = int(h5[f"cameras/{c}"].shape[0])
            if rows != n_frames:
                raise SystemExit(f"camera {c} has {rows} rows, {cameras[0]} has {n_frames}: the "
                                 f"views are not frame-aligned.")

        ep_len = np.asarray(h5["ep_len"][:], dtype=np.int64)
        ep_offset = np.asarray(h5["ep_offset"][:], dtype=np.int64)
        if int(ep_len.sum()) != n_frames:
            raise SystemExit(f"sum(ep_len)={int(ep_len.sum())} != {n_frames} frames.")
        if not np.array_equal(ep_offset, np.concatenate([[0], np.cumsum(ep_len)[:-1]])):
            raise SystemExit("ep_offset is not the cumulative sum of ep_len.")

        # State streams: small, copied verbatim so the dataset's loader finds them where it
        # expects. Statistics come from the same arrays, in float64.
        stats_state = {}
        for key in h5["state"].keys():
            arr = np.asarray(h5[f"state/{key}"][:], dtype=np.float32)
            np.save(out / "state" / f"{key}.npy", arr)
            a64 = arr.astype(np.float64)
            stats_state[key] = {"mean": a64.mean(axis=0).tolist(),
                                "std": a64.std(axis=0).tolist()}
        np.save(out / "timestamps.npy", np.asarray(h5["timestamps"][:], dtype=np.int64))

        meta = {
            "cameras": cameras,
            "n_frames": n_frames,
            "image_size": int(attrs.get("image_size", 224)),
            "jpeg_quality": int(attrs.get("jpeg_quality", 95)),
            "source": str(h5_path),
            "ep_len": ep_len.tolist(),
            "ep_offset": ep_offset.tolist(),
            "episode_ids": _decode(h5["episode_ids"][:]),
            # No "latents"/"ae": nothing here is encoded. Recorded so the origin is obvious.
            "obs_mode": "image",
        }
        if "instructions" in h5:
            meta["instructions"] = _decode(h5["instructions"][:])

    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    (out / "stats.json").write_text(json.dumps({"state": stats_state}, indent=1))
    print(f"[prepare] {out}")
    print(f"  {n_frames:,} frames | {len(ep_len)} episodes | {len(cameras)} cameras "
          f"{cameras} | image_size {meta['image_size']}")
    widths = ", ".join(f"{k}({len(v['mean'])})" for k, v in sorted(stats_state.items()))
    print(f"  state streams: {widths}")
    print(f"  source: {h5_path}")
    print(f"  -> use as a mixture-config `path` with data.obs_mode: image")


if __name__ == "__main__":
    main()
