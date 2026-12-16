#!/usr/bin/env python3
"""Stage the recorded-JPEG HDF5 files of a mixture config onto local disk.

The image-observation BC path (``data.obs_mode: image``) reads one JPEG per camera per sampled
frame. Random single-frame reads measure ~78 ms/img on this cluster's NFS versus ~0.06 ms warm from
a local copy — ~3.7 s versus ~7 ms of I/O per training step — so the source h5 has to be local.
This copies the files a mixture config needs and prints the env var that points the dataset at
them.

    python -m data_prep.stage_h5 --mixture configs/data/mug_h2.yaml \
        --dest /path/to/local/wm_h5 [--dry-run] [--verify]

Sequential NFS throughput here is ~20 MB/s and parallel streams do not help (the link saturates),
so budget roughly an hour for the 91 GiB bottles pair. Already-staged files with a matching size
are skipped, so the command is safe to re-run and to interrupt.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from policy.h5_source import check_alignment, path_fstype  # noqa: E402
from world_model.latent_sequence_dataset import _resolve_data_root  # noqa: E402


def sources_of(mixture_config: str):
    """(data_dir, source_h5, cameras) per file in a mixture config, in config order."""
    with open(mixture_config) as f:
        cfg = yaml.safe_load(f)
    default_cams = cfg.get("cameras")
    out = []
    for entry in cfg["files"]:
        d = _resolve_data_root([entry["path"]])[0]
        with open(d / "meta.json") as f:
            meta = json.load(f)
        cams = entry.get("cameras", default_cams) or meta["cameras"]
        out.append((d, Path(meta["source"]), list(cams)))
    return out


def copy_with_progress(src: Path, dst: Path, block: int = 32 << 20) -> float:
    """Sequential copy with a one-line progress readout. Returns MB/s."""
    total = src.stat().st_size
    tmp = dst.with_suffix(dst.suffix + ".part")
    done, t0, t_last = 0, time.time(), 0.0
    with open(src, "rb") as fi, open(tmp, "wb") as fo:
        while True:
            chunk = fi.read(block)
            if not chunk:
                break
            fo.write(chunk)
            done += len(chunk)
            now = time.time()
            if now - t_last > 2.0:
                rate = done / max(now - t0, 1e-9) / 2**20
                eta = (total - done) / max(done / max(now - t0, 1e-9), 1)
                print(f"\r  {dst.name}: {done/2**30:6.1f}/{total/2**30:.1f} GiB "
                      f"({100*done/total:5.1f}%) {rate:6.1f} MB/s  ETA {eta/60:5.1f} min",
                      end="", flush=True)
                t_last = now
    tmp.rename(dst)
    dt = time.time() - t0
    print(f"\r  {dst.name}: {total/2**30:.1f} GiB in {dt/60:.1f} min "
          f"({total/max(dt,1e-9)/2**20:.1f} MB/s)" + " " * 20, flush=True)
    return total / max(dt, 1e-9) / 2**20


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage a mixture's source HDF5 files locally.")
    ap.add_argument("--mixture", required=True, help="configs/data/*.yaml")
    ap.add_argument("--dest", required=True, help="local directory (must be on local disk)")
    ap.add_argument("--dry-run", action="store_true", help="report sizes and exit")
    ap.add_argument("--verify", action="store_true",
                    help="run the row-alignment guards against the staged copies and exit")
    args = ap.parse_args()

    dest = Path(args.dest)
    entries = sources_of(args.mixture)
    uniq = {}
    for data_dir, src, cams in entries:
        uniq.setdefault(src, []).append((data_dir, cams))

    if args.verify:
        ok = True
        for src, users in uniq.items():
            local = dest / src.name
            for data_dir, cams in users:
                try:
                    check_alignment(data_dir, local, cams)
                    print(f"[stage] OK  {data_dir.name} <-> {local.name} ({len(cams)} cameras)")
                except Exception as e:
                    ok = False
                    print(f"[stage] FAIL {data_dir.name} <-> {local.name}: {e}")
        raise SystemExit(0 if ok else 1)

    dest.mkdir(parents=True, exist_ok=True)
    fstype = path_fstype(dest)
    if fstype.startswith(("nfs", "cifs", "smb", "fuse.")):
        raise SystemExit(f"--dest {dest} is on a {fstype!r} mount; staging there buys nothing.")

    todo, staged = [], []
    for src in uniq:
        local = dest / src.name
        size = src.stat().st_size
        if local.exists() and local.stat().st_size == size:
            staged.append((local, size))
        else:
            todo.append((src, local, size))
    need = sum(s for _, _, s in todo)
    free = shutil.disk_usage(dest).free
    print(f"[stage] mixture {args.mixture}")
    print(f"[stage] dest {dest} ({fstype}), free {free/2**30:.1f} GiB")
    for local, size in staged:
        print(f"[stage]   already staged: {local.name} ({size/2**30:.1f} GiB)")
    for src, _, size in todo:
        print(f"[stage]   to copy: {src} ({size/2**30:.1f} GiB)")
    print(f"[stage] need {need/2**30:.1f} GiB, free {free/2**30:.1f} GiB")
    if need > free * 0.98:
        raise SystemExit(f"[stage] not enough space: need {need/2**30:.1f} GiB, "
                         f"free {free/2**30:.1f} GiB.")
    if args.dry_run:
        print("[stage] --dry-run: nothing copied.")
        return
    for src, local, _ in todo:
        copy_with_progress(src, local)
    print(f"\n[stage] done. Point the dataset at the local copies with:\n"
          f"    export WM_H5_ROOT={dest}\n"
          f"Then check alignment:  python data_prep/stage_h5.py "
          f"--mixture {args.mixture} --dest {dest} --verify")


if __name__ == "__main__":
    main()
