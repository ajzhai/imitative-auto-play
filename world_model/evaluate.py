#!/usr/bin/env python3
"""Score a world model's PREDICTION QUALITY on a BC-rollout evaluation set.

Feeds the world model the ``num_hist`` real context frames of each held-out (start, goal) pair plus
the action sequence the BC policy actually executed, rolls it out ``horizon`` steps, decodes the
predicted latents to RGB, and measures PSNR / SSIM / LPIPS against the true recorded frames at every
future timestep. Aggregates per timestep so you can see how error grows with prediction distance.

    python -m world_model.evaluate --config configs/eval/mug_task_rollouts.yaml \
        --wm-checkpoint checkpoints/world_model/mug_h2.pt --output-dir work_dirs/eval/task_rollouts/mug_h2

Input is a dataset from ``sim.make_eval_set`` (the h5, for ground-truth pixels) together with its
DC-AE encoding from ``data_prep.preprocess_latents`` (the latents the WM actually consumes). The AE
MUST be the one the world model was trained with -- the WM predicts in that autoencoder's latent
space, and encoding with a different AE would score it against a distribution it never saw.

THREE references are reported at every timestep, because two of them are needed to interpret the
first:

  vs_gt     decode(WM prediction)  vs  the true recorded frame.  The number you care about. It
            contains BOTH world-model error and autoencoder reconstruction error.
  ae_floor  decode(encode(true frame))  vs  the true recorded frame.  The autoencoder's own error,
            independent of the world model -- no latent-space WM can do better than this. If vs_gt
            is near ae_floor the world model is not the bottleneck.
  vs_recon  decode(WM prediction)  vs  decode(encode(true frame)).  World-model error with the
            autoencoder's contribution largely removed: the cleanest read on the dynamics model.

Metric conventions: PSNR on [0,1] RGB with data_range=1 (per image, then averaged); SSIM from
torchmetrics (Gaussian window 11, sigma 1.5, data_range=1); LPIPS from the `lpips` package on
[-1,1] inputs, VGG backbone by default. All are computed per (pair, timestep, camera) and kept, so
any other aggregation can be recomputed from ``per_pair.npz`` without re-running the model.

The world model is stochastic (fresh diffusion noise per call); ``samples_per_pair`` rollouts are
drawn and averaged, seeded from ``seed`` so a rerun reproduces the same noise.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_OFFLINE", "1")
# Some network filesystems have no working file locking (fcntl returns EAGAIN); h5py must not try.
os.environ.setdefault("HDF5_USE_FILE_LOCKING", "FALSE")

import h5py
import numpy as np
import torch
import yaml

from world_model import ae_io
from world_model.generative_world_model import GenerativeWorldModel

_EPS = 1e-12


# ── metrics ────────────────────────────────────────────────────────────────────
class Metrics:
    """PSNR / SSIM / LPIPS on [0,1] RGB batches, returned PER IMAGE (no reduction)."""

    def __init__(self, device: torch.device, lpips_net: str = "vgg", chunk: int = 64) -> None:
        import lpips
        from torchmetrics.functional.image import structural_similarity_index_measure as ssim

        self.device, self.chunk, self._ssim = device, int(chunk), ssim
        self.lpips = lpips.LPIPS(net=lpips_net, verbose=False).to(device).eval()
        for p in self.lpips.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, ref: torch.Tensor) -> Dict[str, torch.Tensor]:
        """``(N,3,H,W)`` in [0,1] -> ``{psnr, ssim, lpips}``, each ``(N,)`` float32 on CPU.

        Chunked because a full batch of 500x30x3 images would not fit; the metrics are per-image so
        chunking is exact, not an approximation.
        """
        out = {k: [] for k in ("psnr", "ssim", "lpips")}
        for i in range(0, pred.shape[0], self.chunk):
            p, r = pred[i:i + self.chunk], ref[i:i + self.chunk]
            mse = ((p - r) ** 2).flatten(1).mean(1)
            out["psnr"].append((10.0 * torch.log10(1.0 / mse.clamp_min(_EPS))).cpu())
            out["ssim"].append(self._ssim(p, r, data_range=1.0, reduction="none").cpu())
            out["lpips"].append(self.lpips(p * 2 - 1, r * 2 - 1).flatten().cpu())
        return {k: torch.cat(v).float() for k, v in out.items()}


# ── distribution metrics (FID / FVD) ───────────────────────────────────────────
# These are DISTRIBUTION distances, not per-sample scores: there is no such thing as the FID of one
# frame. Both compare the set of predictions against the set of references, so they are reported
# once per run (per reference), not per timestep -- unlike PSNR/SSIM/LPIPS above.
class _Frechet:
    """Streaming mean + covariance of a feature set (float64), so features are never all held."""

    def __init__(self, dim: int) -> None:
        self.n, self.dim = 0, int(dim)
        self.s = np.zeros(dim, np.float64)
        self.ss = np.zeros((dim, dim), np.float64)

    def update(self, feats: torch.Tensor) -> None:
        f = feats.detach().to(torch.float64).cpu().numpy()
        self.n += f.shape[0]
        self.s += f.sum(0)
        self.ss += f.T @ f

    def stats(self):
        if self.n < 2:
            raise ValueError(f"need >= 2 samples for a covariance, got {self.n}")
        mu = self.s / self.n
        sigma = (self.ss - self.n * np.outer(mu, mu)) / (self.n - 1)
        return mu, sigma


def frechet_distance(mu1, s1, mu2, s2, eps: float = 1e-6) -> float:
    """``|mu1-mu2|^2 + tr(S1 + S2 - 2(S1 S2)^1/2)`` -- the Frechet/Wasserstein-2 distance between two
    Gaussians, which is what both FID and FVD are. Guarded exactly the way the reference FID
    implementation is: a product of two PSD matrices can come back from ``sqrtm`` with a small
    imaginary part or fail outright, so nudge the diagonal and retry before trusting it."""
    from scipy import linalg

    def _sqrtm(m):  # scipy >=1.18 returns the matrix alone; older returns (matrix, errest)
        r = linalg.sqrtm(m)
        return r[0] if isinstance(r, tuple) else r

    diff = mu1 - mu2
    covmean = _sqrtm(s1 @ s2)
    if not np.isfinite(covmean).all():
        offset = np.eye(s1.shape[0]) * eps
        covmean = _sqrtm((s1 + offset) @ (s2 + offset))
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            raise ValueError(f"sqrtm produced a large imaginary component: "
                             f"{np.max(np.abs(np.diagonal(covmean).imag))}")
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


class DistributionMetrics:
    """Accumulates Inception (FID) and I3D (FVD) features for the pred / recon / gt sets.

    FID pools every (pair, timestep, camera) frame into one distribution -- 500 x 30 x 3 = 45,000
    samples against a 2048-d feature, which is the only configuration here where the covariance is
    not rank-deficient. FVD works on whole clips: one 30-frame clip per (pair, camera), so 500 per
    camera and 1500 pooled, against a 400-d feature.
    """

    SETS = ("pred", "recon", "gt")

    def __init__(self, device, cameras, i3d_path: str, img_chunk: int = 64, clip_chunk: int = 4,
                 want_fid: bool = True, want_fvd: bool = True) -> None:
        self.device, self.cameras = device, list(cameras)
        self.img_chunk, self.clip_chunk = int(img_chunk), int(clip_chunk)
        self.want_fid, self.want_fvd = bool(want_fid), bool(want_fvd)
        self.fid = {}
        self.fvd = {}
        if want_fid:
            from torchmetrics.image.fid import NoTrainInceptionV3
            self.inception = NoTrainInceptionV3(name="inception-v3-compat",
                                                features_list=["2048"]).to(device).eval()
            self.fid = {k: _Frechet(2048) for k in self.SETS}
        if want_fvd:
            path = Path(i3d_path)
            if not path.exists():
                raise FileNotFoundError(
                    f"FVD needs the I3D feature extractor at {path}. Fetch it once with:\n"
                    f"  curl -L -o {path} "
                    f"'https://www.dropbox.com/s/ge9e5ujwgetktms/i3d_torchscript.pt?dl=1'\n"
                    f"(51 MB; the StyleGAN-V torchscript export used by essentially all FVD numbers "
                    f"in the literature). Set fvd_i3d_path, or compute_fvd: false to skip.")
            self.i3d = torch.jit.load(str(path)).to(device).eval()
            self.fvd = {k: {c: [] for c in self.cameras} for k in self.SETS}

    @torch.no_grad()
    def _inception_feats(self, imgs: torch.Tensor) -> torch.Tensor:
        """``(N,3,H,W)`` in [0,1] -> ``(N,2048)``. The extractor takes uint8, as FID is defined on."""
        out = []
        for i in range(0, imgs.shape[0], self.img_chunk):
            u8 = imgs[i:i + self.img_chunk].mul(255).round_().clamp_(0, 255).to(torch.uint8)
            out.append(self.inception(u8).float())
        return torch.cat(out)

    @torch.no_grad()
    def _i3d_feats(self, clips: torch.Tensor) -> torch.Tensor:
        """``(N,3,T,H,W)`` in [0,1] -> ``(N,400)``. ``rescale=False`` means the net wants [-1,1];
        ``resize=False`` means it wants 224x224 already, which is exactly what the dataset stores."""
        out = []
        for i in range(0, clips.shape[0], self.clip_chunk):
            x = clips[i:i + self.clip_chunk].mul(2).sub_(1)
            out.append(self.i3d(x, rescale=False, resize=False, return_features=True).float())
        return torch.cat(out)

    @torch.no_grad()
    def update(self, which: str, rgb: torch.Tensor, n_pairs: int, horizon: int) -> None:
        """``rgb`` is ``(n_pairs*horizon, V, 3, H, W)`` in [0,1], pair-major then timestep."""
        V = len(self.cameras)
        if self.want_fid:
            self.fid[which].update(self._inception_feats(rgb.reshape(-1, *rgb.shape[2:])))
        if self.want_fvd:
            # (P*T, V, 3, H, W) -> one (3, T, H, W) clip per (pair, camera)
            clips = (rgb.reshape(n_pairs, horizon, V, *rgb.shape[2:])
                        .permute(0, 2, 3, 1, 4, 5).reshape(n_pairs * V, *rgb.shape[2:3], horizon,
                                                           *rgb.shape[-2:]))
            feats = self._i3d_feats(clips).reshape(n_pairs, V, -1)
            for vi, cam in enumerate(self.cameras):
                self.fvd[which][cam].append(feats[:, vi].cpu())

    def compute(self) -> dict:
        """-> ``{fid: {ref: value}, fvd: {ref: {overall, per_camera}}, n_samples: {...}}``."""
        refs = {"vs_gt": ("pred", "gt"), "vs_recon": ("pred", "recon"), "ae_floor": ("recon", "gt")}
        out: dict = {}
        if self.want_fid:
            st = {k: v.stats() for k, v in self.fid.items()}
            out["fid"] = {r: frechet_distance(*st[a], *st[b]) for r, (a, b) in refs.items()}
            out["fid_n"] = {k: v.n for k, v in self.fid.items()}
            out["fid_feature_dim"] = 2048
        if self.want_fvd:
            cat = {k: {c: torch.cat(v).numpy().astype(np.float64) for c, v in d.items()}
                   for k, d in self.fvd.items()}
            def gauss(x):
                return x.mean(0), np.cov(x, rowvar=False)
            out["fvd"] = {}
            for r, (a, b) in refs.items():
                per_cam = {c: frechet_distance(*gauss(cat[a][c]), *gauss(cat[b][c]))
                           for c in self.cameras}
                pool_a = np.concatenate([cat[a][c] for c in self.cameras])
                pool_b = np.concatenate([cat[b][c] for c in self.cameras])
                out["fvd"][r] = {"overall": frechet_distance(*gauss(pool_a), *gauss(pool_b)),
                                 "per_camera": per_cam}
            out["fvd_n_clips_per_camera"] = int(next(iter(cat["pred"].values())).shape[0])
            out["fvd_feature_dim"] = 400
        return out


# ── data ───────────────────────────────────────────────────────────────────────
class EvalSet:
    """A ``sim.make_eval_set`` dataset plus its DC-AE encoding, joined on the frame axis."""

    def __init__(self, h5_path: str, latents_dir: str, proprio_keys, action_keys) -> None:
        self.h5_path, self.dir = str(h5_path), Path(latents_dir)
        self.f = h5py.File(self.h5_path, "r")
        self.attrs = dict(self.f.attrs)
        self.meta = json.loads((self.dir / "meta.json").read_text())
        self.cameras = list(self.meta["cameras"])
        if list(self.attrs["cameras"]) != self.cameras:
            raise ValueError(f"camera order differs: h5 {list(self.attrs['cameras'])} vs latents "
                             f"{self.cameras}. Per-view embeddings make a permutation a silent shift.")
        self.ep_offset = np.asarray(self.meta["ep_offset"], np.int64)
        self.ep_len = np.asarray(self.meta["ep_len"], np.int64)
        if not np.array_equal(self.ep_offset, self.f["ep_offset"][:]):
            raise ValueError(f"{self.dir} was encoded from a different h5 than {self.h5_path} "
                             f"(ep_offset differs)")
        self.T = int(self.attrs["frames_per_pair"])
        self.n_pairs = int(self.attrs["n_pairs"])
        self.num_context = int(self.attrs["num_context"])
        self.provenance = {"source": "make_wm_eval_set", "eval_h5": self.h5_path,
                           "latents_dir": str(self.dir), "k": int(self.attrs["k"]),
                           "bc_checkpoint": str(self.attrs["bc_checkpoint"])}
        self.latents = [np.load(self.dir / "latents" / f"{c}.npy", mmap_mode="r") for c in self.cameras]
        self.proprio = self._stream(proprio_keys)
        self.action = self._stream(action_keys)

    def _stream(self, keys) -> np.ndarray:
        return np.concatenate([np.load(self.dir / "state" / f"{k}.npy", mmap_mode="r") for k in keys],
                              axis=1).astype(np.float32)

    def frames(self, pair: int) -> np.ndarray:
        off = int(self.ep_offset[pair])
        return np.arange(off, off + self.T, dtype=np.int64)

    def latent_block(self, idx: np.ndarray) -> np.ndarray:
        """``(n, V, C, h, w)`` float32 for the given global frame indices."""
        return np.stack([np.asarray(lat[idx], np.float32) for lat in self.latents], axis=1)

    def gt_images(self, idx: np.ndarray) -> np.ndarray:
        """``(n, V, 3, H, W)`` uint8 -- the recorded JPEGs, the true pixels."""
        from PIL import Image
        import io as _io
        out = np.empty((len(idx), len(self.cameras)), dtype=object)
        for vi, cam in enumerate(self.cameras):
            ds = self.f[f"cameras/{cam}"]
            for j, fi in enumerate(idx):
                img = Image.open(_io.BytesIO(ds[int(fi)].tobytes())).convert("RGB")
                out[j, vi] = np.asarray(img).transpose(2, 0, 1)
        return np.stack([np.stack(list(r)) for r in out])

    def batch(self, lo: int, hi: int, num_ctx: int, horizon: int) -> dict:
        """Clips ``[lo, hi)`` as the tensors the rollout + metrics need (numpy, caller moves them)."""
        idx = np.stack([self.frames(p) for p in range(lo, hi)])            # (b, T) global frames
        ctx_f, fut_f = idx[:, :num_ctx], idx[:, num_ctx:num_ctx + horizon]
        b = hi - lo
        return {
            "ctx_lat": self.latent_block(ctx_f.reshape(-1)).reshape(b, num_ctx, *self.obs_shape),
            "ctx_prop": self.proprio[ctx_f.reshape(-1)].reshape(b, num_ctx, -1),
            "act": self.action[idx[:, :num_ctx + horizon].reshape(-1)].reshape(b, num_ctx + horizon, -1),
            "gt_lat": self.latent_block(fut_f.reshape(-1)),
            "gt_rgb": self.gt_images(fut_f.reshape(-1)),
        }

    @property
    def obs_shape(self):
        return (len(self.cameras), *self.latents[0].shape[1:])

    def close(self) -> None:
        self.f.close()


# ── recorded-trajectory source ─────────────────────────────────────────────────
class RecordedSet:
    """Clips drawn from the RECORDED val episodes of a mixture config -- no BC policy, no sim.

    This scores the world model on the demonstration distribution it was trained to model, using the
    actions that were actually recorded. (``EvalSet`` instead scores it on a BC policy's actions
    executed in MuJoCo -- a different question, and one that needs a policy and a rerendered root.)

    Clips are ``num_hist + horizon`` contiguous frames inside a single episode. Every such start is a
    candidate -- they overlap -- and ``num_clips`` are sampled uniformly without replacement from the
    pool across all val episodes of all files in the mixture.

    The movement filter mirrors the one in ``sim.make_eval_set`` / ``run_eval``: a clip is kept only
    if ``||proprio[last predicted frame] - proprio[last context frame]||_2 >= min_proprio_delta``.
    Without it a large share of clips sit in a still stretch, where predicting "nothing changes" is
    both trivial and flattering.
    """

    class _File:
        def __init__(self, wm_dir: Path, cameras, proprio_keys, action_keys) -> None:
            self.dir = wm_dir
            self.meta = json.loads((wm_dir / "meta.json").read_text())
            self.latents = [np.load(wm_dir / "latents" / f"{c}.npy", mmap_mode="r") for c in cameras]
            cat = lambda keys: np.concatenate(
                [np.load(wm_dir / "state" / f"{k}.npy", mmap_mode="r") for k in keys], axis=1)
            self.proprio = cat(proprio_keys).astype(np.float32)
            self.action = cat(action_keys).astype(np.float32)
            self.h5 = h5py.File(self.meta["source"], "r")
            self.cameras = list(cameras)

        def images(self, frames: np.ndarray) -> np.ndarray:
            from PIL import Image
            import io as _io
            out = np.empty((len(frames), len(self.cameras)), dtype=object)
            for vi, cam in enumerate(self.cameras):
                ds = self.h5[f"cameras/{cam}"]
                for j, fi in enumerate(frames):
                    out[j, vi] = np.asarray(
                        Image.open(_io.BytesIO(ds[int(fi)].tobytes())).convert("RGB")).transpose(2, 0, 1)
            return np.stack([np.stack(list(r)) for r in out])

    def __init__(self, mixture_config: str, split: str, proprio_keys, action_keys,
                 num_hist: int, horizon: int, num_clips: int, min_proprio_delta: float,
                 seed: int = 0) -> None:
        from world_model.latent_sequence_dataset import episodes_for_split  # MuJoCo-free twin of sim_eval.select_episodes

        episodes, cameras = episodes_for_split(mixture_config, split)
        self.cameras = list(cameras)
        self.T = int(num_hist + horizon)
        self.num_context = int(num_hist)

        dirs = sorted({e["wm_latents_dir"] for e in episodes})
        self.files = [self._File(Path(d), self.cameras, proprio_keys, action_keys) for d in dirs]
        self._dir_idx = {d: i for i, d in enumerate(dirs)}
        for f in self.files:  # every file must share the view order; the embedding is per-view
            if list(f.meta["cameras"]) != self.cameras:
                raise ValueError(f"{f.dir} serves cameras {f.meta['cameras']} but the mixture's first "
                                 f"file serves {self.cameras}; a permutation is a silent shift.")

        # Enumerate every in-episode clip start, keep the ones that actually move, pool, sample.
        cand_file, cand_start, cand_move = [], [], []
        n_total = 0
        for ep in episodes:
            fi = self._dir_idx[ep["wm_latents_dir"]]
            off, L = int(ep["ep_offset"]), int(ep["ep_len"])
            if L < self.T:
                continue
            starts = np.arange(0, L - self.T + 1, dtype=np.int64)
            n_total += len(starts)
            p = self.files[fi].proprio[off:off + L].astype(np.float64)
            move = np.linalg.norm(p[starts + self.T - 1] - p[starts + num_hist - 1], axis=1)
            keep = move >= float(min_proprio_delta)
            cand_file.append(np.full(int(keep.sum()), fi, np.int64))
            cand_start.append(off + starts[keep])
            cand_move.append(move[keep])
        if not cand_start or sum(len(c) for c in cand_start) == 0:
            raise ValueError(f"no clip of {self.T} frames in the {split!r} split moves >= "
                             f"{min_proprio_delta}; lower min_proprio_delta or shorten the horizon")
        cand_file = np.concatenate(cand_file)
        cand_start = np.concatenate(cand_start)
        cand_move = np.concatenate(cand_move)

        rng = np.random.default_rng(int(seed))
        n_pool = len(cand_start)
        if num_clips > n_pool:
            print(f"[eval-gwm] only {n_pool} clips pass the filter; using all of them "
                  f"(asked for {num_clips})", flush=True)
        take = min(int(num_clips), n_pool)
        pick = rng.choice(n_pool, size=take, replace=False)
        pick = pick[np.argsort(cand_start[pick], kind="stable")]  # file/frame order -> h5 locality
        self.clip_file, self.clip_start = cand_file[pick], cand_start[pick]
        self.clip_move = cand_move[pick]
        self.n_pairs = take
        print(f"[eval-gwm] recorded clips: {take} sampled from {n_pool} passing / {n_total} possible "
              f"({100 * n_pool / max(n_total, 1):.1f}% pass movement >= {min_proprio_delta}) "
              f"across {len(episodes)} {split!r} episodes in {len(self.files)} file(s)", flush=True)
        self.provenance = {
            "source": "recorded", "mixture_config": str(mixture_config), "split": str(split),
            "latents_dirs": dirs, "num_clips": take, "clips_available": int(n_pool),
            "clips_possible": int(n_total), "min_proprio_delta": float(min_proprio_delta),
            "clip_seed": int(seed),
            "movement_median": float(np.median(self.clip_move)),
            "movement_min": float(self.clip_move.min()),
        }

    @property
    def obs_shape(self):
        return (len(self.cameras), *self.files[0].latents[0].shape[1:])

    def batch(self, lo: int, hi: int, num_ctx: int, horizon: int) -> dict:
        b = hi - lo
        ctx_lat, ctx_prop, act, gt_lat, gt_rgb = [], [], [], [], []
        for i in range(lo, hi):
            f, s = self.files[int(self.clip_file[i])], int(self.clip_start[i])
            fr = np.arange(s, s + num_ctx + horizon, dtype=np.int64)
            lat = np.stack([np.asarray(l[fr], np.float32) for l in f.latents], axis=1)  # (T,V,C,h,w)
            ctx_lat.append(lat[:num_ctx])
            gt_lat.append(lat[num_ctx:num_ctx + horizon])
            ctx_prop.append(f.proprio[fr[:num_ctx]])
            act.append(f.action[fr])
            gt_rgb.append(f.images(fr[num_ctx:num_ctx + horizon]))
        return {
            "ctx_lat": np.stack(ctx_lat), "ctx_prop": np.stack(ctx_prop), "act": np.stack(act),
            "gt_lat": np.concatenate(gt_lat), "gt_rgb": np.concatenate(gt_rgb),
        }

    def close(self) -> None:
        for f in self.files:
            f.h5.close()


# ── model loading ──────────────────────────────────────────────────────────────
def load_wm(checkpoint: str, device: torch.device, cfg: dict) -> Tuple[GenerativeWorldModel, dict]:
    """Rebuild the WM from its own ``model_args`` (norm_stats included) and apply inference knobs."""
    ckpt = torch.load(checkpoint, map_location=device, weights_only=False)
    wm = GenerativeWorldModel(**ckpt["model_args"]).to(device).eval()
    wm.load_state_dict(ckpt.get("ema") or ckpt["model"])
    data_cfg = ckpt.get("config", {}).get("data", {})
    # frameskip is NOT a model attribute; it lives in the training config (cf. planning/loaders.py).
    wm.frameskip = int(data_cfg.get("frameskip", 1))
    for key in ("dyn_infer_steps", "stabilization_level", "noise_context_at_inference"):
        if cfg.get(key) is not None:
            target = wm.scheduler if key == "stabilization_level" else wm
            setattr(target, key, type(getattr(target, key))(cfg[key]))
    print(f"[eval-gwm] world model: {checkpoint}\n"
          f"           variant={wm.variant} num_hist={wm.num_hist} num_pred={wm.num_pred} "
          f"frameskip={wm.frameskip} dyn_infer_steps={wm.dyn_infer_steps} "
          f"stabilization={wm.scheduler.stabilization_level} "
          f"({'EMA' if ckpt.get('ema') else 'raw'} weights, step {ckpt.get('step')})", flush=True)
    return wm, data_cfg


def load_aes(latents_dir: str, cameras: List[str], device: torch.device) -> list:
    """One ``_AE`` per camera, from the encoding's own provenance -- never guessed."""
    prov = ae_io.read_provenance(latents_dir)          # preprocess.yaml shape: cameras[cam].checkpoint
    missing = [c for c in cameras if c not in prov["cameras"]]
    if missing:
        raise KeyError(f"{latents_dir} has no autoencoder provenance for {missing}")
    spec = {c: prov["cameras"][c]["checkpoint"] for c in cameras}
    uniq = {ck: ae_io.load_ae(ck, device) for ck in sorted(set(spec.values()))}
    for c in cameras:
        print(f"[eval-gwm] AE {c}: {spec[c]}", flush=True)
    return [uniq[spec[c]] for c in cameras]


@torch.no_grad()
def decode_views(aes: list, lat: torch.Tensor, chunk: int = 64) -> torch.Tensor:
    """``(N, V, C, h, w)`` raw latents -> ``(N, V, 3, H, W)`` RGB in [0,1].

    Decoded per view because each camera may have its own autoencoder (top and wrist are separate
    checkpoints in every mug/bottles dataset here).
    """
    outs = []
    for vi, ae in enumerate(aes):
        parts = [ae_io.decode_latents(ae, lat[i:i + chunk, vi]) for i in range(0, lat.shape[0], chunk)]
        outs.append(torch.cat(parts))
    return torch.stack(outs, dim=1)


# ── aggregation + output ───────────────────────────────────────────────────────
_REFS = ("vs_gt", "vs_recon", "ae_floor")
_METRICS = ("psnr", "ssim", "lpips")


def aggregate(raw: Dict[str, np.ndarray], cameras: List[str], horizon: int) -> dict:
    """``raw[ref][metric] -> (P, T, V)`` into per-timestep means over pairs (per camera + overall).

    ``sem`` is over pairs, which is the sampling unit; it is what says whether a difference between
    two world models at timestep t is real.
    """
    out = {"timesteps": list(range(1, horizon + 1)), "cameras": list(cameras), "per_timestep": []}
    for t in range(horizon):
        row: dict = {"t": t + 1}
        for ref in _REFS:
            row[ref] = {}
            for met in _METRICS:
                a = raw[ref][met][:, t, :]                       # (P, V)
                overall = a.mean(axis=1)                          # per pair, averaged over cameras
                row[ref][met] = {
                    "mean": float(overall.mean()),
                    "std": float(overall.std(ddof=1)),
                    "sem": float(overall.std(ddof=1) / np.sqrt(len(overall))),
                    "per_camera": {c: float(a[:, v].mean()) for v, c in enumerate(cameras)},
                }
        out["per_timestep"].append(row)
    out["overall"] = {ref: {met: float(raw[ref][met].mean()) for met in _METRICS} for ref in _REFS}
    return out


def write_results(out_dir: Path, agg: dict, raw: Dict[str, np.ndarray], provenance: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "results.json").write_text(json.dumps({"provenance": provenance, **agg}, indent=2))

    # Long-format CSV: one row per (timestep, reference, metric, camera|"all").
    lines = ["timestep,reference,metric,camera,value,std,sem,n_pairs"]
    n = raw["vs_gt"]["psnr"].shape[0]
    for row in agg["per_timestep"]:
        for ref in _REFS:
            for met in _METRICS:
                d = row[ref][met]
                lines.append(f"{row['t']},{ref},{met},all,{d['mean']:.6f},{d['std']:.6f},{d['sem']:.6f},{n}")
                for cam, v in d["per_camera"].items():
                    lines.append(f"{row['t']},{ref},{met},{cam},{v:.6f},,,{n}")
    (out_dir / "results.csv").write_text("\n".join(lines) + "\n")

    np.savez_compressed(out_dir / "per_pair.npz",
                        cameras=np.array(agg["cameras"]),
                        **{f"{ref}__{met}": raw[ref][met] for ref in _REFS for met in _METRICS})
    _plot(out_dir, agg)
    print(f"[eval-gwm] wrote {out_dir}/results.json, results.csv, per_pair.npz, curves.png", flush=True)


def _plot(out_dir: Path, agg: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"[eval-gwm] no plot ({exc})", flush=True)
        return
    ts = agg["timesteps"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), dpi=120)
    for ax, met in zip(axes, _METRICS):
        for ref in _REFS:
            m = np.array([r[ref][met]["mean"] for r in agg["per_timestep"]])
            s = np.array([r[ref][met]["sem"] for r in agg["per_timestep"]])
            ax.plot(ts, m, label=ref, lw=1.8, ls="--" if ref == "ae_floor" else "-")
            ax.fill_between(ts, m - s, m + s, alpha=0.2)
        ax.set_xlabel("prediction timestep"); ax.set_title(met.upper()); ax.grid(alpha=0.3)
        ax.set_xlim(ts[0], ts[-1])
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "curves.png")
    plt.close(fig)


# ── main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    ap = argparse.ArgumentParser(description="Score a world model's prediction quality.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--limit", type=int, default=None, help="cap the number of pairs (smoke tests)")
    ap.add_argument("--wm-checkpoint", default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    for k, v in (("wm_checkpoint", args.wm_checkpoint), ("output_dir", args.output_dir),
                 ("device", args.device)):
        if v is not None:
            cfg[k] = v
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.manual_seed(int(cfg.get("seed", 0)))
    torch.cuda.manual_seed_all(int(cfg.get("seed", 0)))

    wm, data_cfg = load_wm(cfg["wm_checkpoint"], device, cfg)
    if wm.frameskip != 1:
        raise NotImplementedError(
            f"this world model was trained with frameskip={wm.frameskip}. The eval set stores one "
            f"action per 30 Hz frame, so a frameskip>1 model needs the actions re-chunked and the "
            f"horizon divided -- untested, so refusing rather than silently misaligning them.")

    pk = (cfg.get("proprio_keys") or data_cfg.get("proprio_keys")
          or ("left_arm_proprio", "right_arm_proprio"))
    ak = (cfg.get("action_keys") or data_cfg.get("action_keys")
          or ("left_command_state", "right_command_state"))
    if cfg.get("mixture_config"):
        # Recorded-trajectory mode: clips sampled from a dataset config's held-out episodes.
        if cfg.get("eval_h5"):
            raise ValueError("set either mixture_config (recorded clips) or eval_h5 "
                             "(a sim.make_eval_set dataset), not both")
        horizon_cfg = int(cfg.get("horizon") or 0)
        if not horizon_cfg:
            raise ValueError("recorded mode needs an explicit `horizon` (there is no fixed clip "
                             "length to infer it from)")
        ds = RecordedSet(cfg["mixture_config"], str(cfg.get("split", "val")), pk, ak,
                         num_hist=wm.num_hist, horizon=horizon_cfg,
                         num_clips=int(cfg.get("num_clips", 500)),
                         min_proprio_delta=float(cfg.get("min_proprio_delta", 0.0) or 0.0),
                         seed=int(cfg.get("clip_seed", cfg.get("seed", 0))))
        latents_dir_for_ae = ds.provenance["latents_dirs"][0]
    else:
        ds = EvalSet(cfg["eval_h5"], cfg["latents_dir"],
                     pk, ak)
        latents_dir_for_ae = cfg["latents_dir"]
    if list(data_cfg.get("cameras", ds.cameras)) != ds.cameras:
        raise ValueError(f"the WM was trained on cameras {data_cfg['cameras']} but this data serves "
                         f"{ds.cameras}; the per-view embedding would be misapplied.")
    num_ctx = int(ds.num_context)
    if num_ctx != wm.num_hist:
        raise ValueError(f"dataset stores num_context={num_ctx} demo frames but the WM needs "
                         f"num_hist={wm.num_hist} context frames. Rebuild the eval set with "
                         f"num_context: {wm.num_hist}.")
    horizon = int(cfg.get("horizon") or (ds.T - num_ctx))
    if horizon > ds.T - num_ctx:
        raise ValueError(f"horizon={horizon} exceeds the {ds.T - num_ctx} future frames stored")
    n_pairs = min(int(cfg.get("num_pairs") or ds.n_pairs), ds.n_pairs)
    if args.limit is not None:
        n_pairs = min(n_pairs, args.limit)
    n_samples = int(cfg.get("samples_per_pair", 1))

    aes = load_aes(latents_dir_for_ae, ds.cameras, device)
    metrics = Metrics(device, str(cfg.get("lpips_net", "vgg")), int(cfg.get("metric_chunk", 64)))
    want_fid, want_fvd = bool(cfg.get("compute_fid", True)), bool(cfg.get("compute_fvd", True))
    dist = (DistributionMetrics(
        device, ds.cameras, str(cfg.get("fvd_i3d_path", "")),
        img_chunk=int(cfg.get("metric_chunk", 64)), clip_chunk=int(cfg.get("fvd_clip_chunk", 4)),
        want_fid=want_fid, want_fvd=want_fvd) if (want_fid or want_fvd) else None)
    V, B = len(ds.cameras), int(cfg.get("batch_size", 8))
    print(f"[eval-gwm] {n_pairs} pairs x {horizon} future steps x {V} cameras | "
          f"{n_samples} sample(s)/pair | batch {B}", flush=True)

    raw = {ref: {m: np.zeros((n_pairs, horizon, V), np.float32) for m in _METRICS} for ref in _REFS}
    import time
    t0 = time.time()
    for lo in range(0, n_pairs, B):
        hi = min(lo + B, n_pairs)
        bt = ds.batch(lo, hi, num_ctx, horizon)
        ctx_lat = torch.from_numpy(np.ascontiguousarray(bt["ctx_lat"])).to(device)
        ctx_prop = torch.from_numpy(np.ascontiguousarray(bt["ctx_prop"])).to(device)
        act = torch.from_numpy(np.ascontiguousarray(bt["act"])).to(device)
        gt_lat = torch.from_numpy(np.ascontiguousarray(bt["gt_lat"])).to(device)     # (b*h, V, C, y, x)
        gt_rgb = torch.from_numpy(bt["gt_rgb"]).to(device).float().div_(255.0)
        recon_rgb = decode_views(aes, gt_lat)                                        # the AE floor

        preds = []
        for _ in range(n_samples):
            pl, _ = wm.rollout(ctx_lat, ctx_prop, act, horizon)                      # (b, h, V, C, y, x)
            preds.append(decode_views(aes, pl.reshape(-1, V, *pl.shape[3:])))
        pred_rgb = torch.stack(preds).mean(0) if n_samples > 1 else preds[0]

        if dist is not None:  # same tensors, so FID/FVD cost no extra decode
            for name, t in (("pred", pred_rgb), ("recon", recon_rgb), ("gt", gt_rgb)):
                dist.update(name, t, hi - lo, horizon)
        flat = lambda x: x.reshape(-1, *x.shape[2:])                                 # (n,V,3,H,W)->(n*V,...)
        for ref, (a, b) in (("vs_gt", (pred_rgb, gt_rgb)), ("vs_recon", (pred_rgb, recon_rgb)),
                            ("ae_floor", (recon_rgb, gt_rgb))):
            res = metrics(flat(a), flat(b))
            for m in _METRICS:
                raw[ref][m][lo:hi] = res[m].numpy().reshape(hi - lo, horizon, V)
        del ctx_lat, ctx_prop, act, gt_lat, gt_rgb, recon_rgb, pred_rgb, preds
        torch.cuda.empty_cache()
        done = hi
        print(f"[eval-gwm] {done}/{n_pairs} pairs | {time.time() - t0:.0f}s "
              f"({(time.time() - t0) / done:.2f}s/pair)", flush=True)

    agg = aggregate(raw, ds.cameras, horizon)
    if dist is not None:
        agg["distribution"] = dist.compute()
    prov = {
        "wm_checkpoint": str(cfg["wm_checkpoint"]), **ds.provenance,
        "n_pairs": n_pairs, "horizon": horizon,
        "num_context": num_ctx, "samples_per_pair": n_samples,
        "cameras": ds.cameras, "lpips_net": str(cfg.get("lpips_net", "vgg")),
        "variant": str(wm.variant),
        "dyn_infer_steps": int(wm.dyn_infer_steps),
        "stabilization_level": int(wm.scheduler.stabilization_level),
        "wm_train_mixture": str(data_cfg.get("mixture_config", "")),
        "seed": int(cfg.get("seed", 0)),
        "compute_fid": want_fid, "compute_fvd": want_fvd,
        "fvd_i3d_path": str(cfg.get("fvd_i3d_path", "")) if want_fvd else None,
        "created_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "elapsed_s": round(time.time() - t0, 1),
    }
    write_results(Path(cfg["output_dir"]), agg, raw, prov)

    print("\n[eval-gwm] mean over all timesteps:")
    for ref in _REFS:
        o = agg["overall"][ref]
        print(f"    {ref:9s} PSNR {o['psnr']:6.2f} dB | SSIM {o['ssim']:.4f} | LPIPS {o['lpips']:.4f}")
    if dist is not None:
        d = agg["distribution"]
        print("\n[eval-gwm] distribution distances (whole-run, not per timestep):")
        if "fid" in d:
            print(f"    FID  (2048-d Inception, {d['fid_n']['pred']:,} frames pooled over "
                  f"all timesteps x cameras)")
            for r, v in d["fid"].items():
                print(f"        {r:9s} {v:9.3f}")
        if "fvd" in d:
            print(f"    FVD  (400-d I3D, {d['fvd_n_clips_per_camera']} clips/camera, "
                  f"{horizon}-frame clips)")
            for r, v in d["fvd"].items():
                cams = "  ".join(f"{c.replace('_camera','')}:{x:.1f}"
                                 for c, x in v["per_camera"].items())
                print(f"        {r:9s} {v['overall']:9.3f}   [{cams}]")
    print("\n[eval-gwm] vs_gt by timestep:")
    for t in (1, 5, 10, 20, horizon):
        if t <= horizon:
            r = agg["per_timestep"][t - 1]["vs_gt"]
            print(f"    t={t:3d}  PSNR {r['psnr']['mean']:6.2f} +/- {r['psnr']['sem']:.2f} | "
                  f"SSIM {r['ssim']['mean']:.4f} | LPIPS {r['lpips']['mean']:.4f}")

    # One paste-ready vs_gt row, last line of the run so it is easy to grab. Values only (no log
    # prefix); a metric that was switched off comes out as an empty field so the columns still line
    # up. PSNR/SSIM/LPIPS are means over every timestep, camera and pair; FID/FVD are whole-run
    # distribution distances, so the row mixes two kinds of number -- see the header.
    o = agg["overall"]["vs_gt"]
    d = agg.get("distribution", {})
    fid = d.get("fid", {}).get("vs_gt")
    fvd = (d.get("fvd", {}).get("vs_gt") or {}).get("overall")
    cells = [f"{o['psnr']:.4f}", f"{o['ssim']:.4f}", f"{o['lpips']:.4f}",
             f"{fid:.4f}" if fid is not None else "", f"{fvd:.4f}" if fvd is not None else ""]
    print("\n[eval-gwm] vs_gt summary (psnr,ssim,lpips,fid,fvd):", flush=True)
    print(",".join(cells), flush=True)
    ds.close()


if __name__ == "__main__":
    main()
