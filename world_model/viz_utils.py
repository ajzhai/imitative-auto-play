"""Drawing / video helpers for world-model rollout visualizations.

Helpers moved from the original ``visualize.py`` (whose own entry point visualized a legacy
deterministic model that is not part of this release); used by ``world_model/visualize.py``
and ``world_model/visualize_paper.py``.
"""

from __future__ import annotations

import subprocess
from io import BytesIO
from pathlib import Path

import h5py
import numpy as np
import torch
from PIL import Image, ImageDraw
from torchvision.utils import make_grid

def read_gt_images(src: h5py.File, cameras, frames: np.ndarray, transform) -> torch.Tensor:
    """Decode original JPEG frames -> [0,1] tensor (T, V, 3, Hs, Ws)."""
    frame_list = frames.tolist()  # strictly increasing -> valid h5py fancy index
    per_view = []
    for cam in cameras:
        ds = src[f"cameras/{cam}"]
        blobs = ds[frame_list]
        view = []
        for blob in blobs:
            with Image.open(BytesIO(bytes(blob))) as im:
                view.append(transform(im.convert("RGB")))
        per_view.append(torch.stack(view))  # (T, 3, Hs, Ws)
    return torch.stack(per_view, dim=1)  # (T, V, 3, Hs, Ws)


PAD = 2  # make_grid inter-cell padding (used to locate column boundaries)


def _to_pil(img: torch.Tensor) -> Image.Image:
    arr = (img.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def _labeled_row(row: torch.Tensor, label: str, margin: int) -> Image.Image:
    """row: (H, 3, Hs, Ws) -> a single horizontal strip with a left text label."""
    grid = make_grid(row, nrow=row.shape[0], padding=PAD)  # (3, Hr, Wr)
    strip = _to_pil(grid)
    canvas = Image.new("RGB", (margin + strip.width, strip.height), (255, 255, 255))
    canvas.paste(strip, (margin, 0))
    ImageDraw.Draw(canvas).text((4, max(0, strip.height // 2 - 8)), label, fill=(0, 0, 0))
    return canvas


def compose_sequence_image(gt, recon, pred, cameras, cell_w, margin: int = 96, dividers=None):
    """gt, recon, pred: (V, T, 3, Hs, Ws) in [0,1]. Returns a PIL image with V
    groups of three rows per view — ground-truth, AE-reconstruction, prediction —
    one column per clip timestep.

    ``dividers`` is an optional list of ``(after_col, color, label)``: a vertical
    line drawn in the padding gap *after* column ``after_col`` (spanning all rows),
    partitioning the prediction timeline into context | teacher-forced | open-loop.
    ``cell_w`` is the per-cell display width, used to locate those column gaps.
    """
    rows = []
    for v, cam in enumerate(cameras):
        rows.append(_labeled_row(gt[v], f"{cam}\nGT", margin))
        rows.append(_labeled_row(recon[v], f"{cam}\nAE-recon", margin))
        rows.append(_labeled_row(pred[v], f"{cam}\npred", margin))
    width = max(r.width for r in rows)
    height = sum(r.height for r in rows)
    out = Image.new("RGB", (width, height), (255, 255, 255))
    y = 0
    for r in rows:
        out.paste(r, (0, y))
        y += r.height

    if dividers:
        draw = ImageDraw.Draw(out)
        pitch = cell_w + PAD
        for after_col, color, label in dividers:
            # midpoint of the padding gap between column `after_col` and the next
            x = margin + PAD + after_col * pitch + cell_w + PAD // 2
            draw.line([(x, 0), (x, height)], fill=color, width=3)
            if label:
                draw.text((x + 4, 2), label, fill=color)
    return out


def _phase(t: int, num_pred: int, num_hist: int):
    """(label, color) for timestep t: context / teacher-forced / open-loop."""
    if t < num_pred:
        return "context", (130, 130, 130)
    if t <= num_hist:
        return "teacher-forced", (40, 120, 255)
    return "open-loop", (230, 60, 60)


def compose_video_frame(gt_t, recon_t, pred_t, cameras, t, total, num_pred, num_hist,
                        margin: int = 64, header: int = 28) -> np.ndarray:
    """One video frame for timestep ``t``: a 3-row (GT / Recon / Pred) × V-column
    (camera views) grid, with a timestep+phase title. Inputs are ``(V, 3, Hs, Ws)``
    in [0,1]. Returns an ``(H, W, 3)`` uint8 array."""
    stack = torch.cat([gt_t, recon_t, pred_t], dim=0)  # (3V, 3, Hs, Ws)
    grid = make_grid(stack, nrow=len(cameras), padding=PAD)  # rows: GT, Recon, Pred
    strip = _to_pil(grid)
    canvas = Image.new("RGB", (margin + strip.width, header + strip.height), (255, 255, 255))
    canvas.paste(strip, (margin, header))
    draw = ImageDraw.Draw(canvas)

    label, color = _phase(t, num_pred, num_hist)
    draw.text((4, 6), f"t={t}/{total - 1}  {label}", fill=color)

    hs, ws = gt_t.shape[-2], gt_t.shape[-1]
    for r, name in enumerate(("GT", "Recon", "Pred")):
        y = header + PAD + r * (hs + PAD) + hs // 2 - 6
        draw.text((4, y), name, fill=(0, 0, 0))
    for c, cam in enumerate(cameras):
        x = margin + PAD + c * (ws + PAD) + 2
        draw.text((x, header - 14), cam, fill=(0, 0, 0))
    return np.asarray(canvas)


def write_mp4(path: Path, frames, fps: int) -> None:
    """Encode a list of (H, W, 3) uint8 frames to an H.264 mp4 via ffmpeg (piped
    raw RGB; no Python video deps). Odd dimensions are padded to even for yuv420p."""
    h, w = frames[0].shape[:2]
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
        "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-crf", "18", str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for f in frames:
        proc.stdin.write(np.ascontiguousarray(f, dtype=np.uint8).tobytes())
    proc.stdin.close()
    err = proc.stderr.read().decode()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed: {err}")


def psnr(a: torch.Tensor, b: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Per-image PSNR (dB) for [0,1] images ``(..., 3, H, W)``; reduces the last
    three dims, so the result has the leading shape of the inputs."""
    mse = ((a - b) ** 2).mean(dim=(-1, -2, -3))
    return 10.0 * torch.log10(1.0 / (mse + eps))


def report_psnr(pred, gt, recon, timesteps, tag: str = "visualize") -> None:
    """Print PSNR of predictions vs GT and vs AE-recon. ``pred``/``gt``/``recon``
    are ``(B, S, V, 3, H, W)`` aligned on the ``S`` predicted timesteps; prints the
    overall mean and a per-timestep breakdown (mean over sequences + views)."""
    p_gt = psnr(pred, gt)      # (B, S, V)
    p_rc = psnr(pred, recon)   # (B, S, V)
    b, s, v = p_gt.shape
    print(
        f"[{tag}] PSNR  pred-vs-GT: {p_gt.mean():.2f} dB | pred-vs-recon: {p_rc.mean():.2f} dB "
        f"(mean over {b} seqs x {s} steps x {v} views)",
        flush=True,
    )
    per_gt, per_rc = p_gt.mean(dim=(0, 2)), p_rc.mean(dim=(0, 2))
    for i, t in enumerate(timesteps):
        print(
            f"[{tag}]   t={t}: pred-vs-GT {per_gt[i]:.2f} dB | pred-vs-recon {per_rc[i]:.2f} dB",
            flush=True,
        )
