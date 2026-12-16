"""Minimal native-PyTorch helpers for single-node (or multi-node) DDP training.

The training scripts (``train.py`` / ``world_model/train.py``) call :func:`setup_distributed`
once at startup. When launched under ``torchrun`` (which sets ``RANK`` / ``WORLD_SIZE``
/ ``LOCAL_RANK``) with ``WORLD_SIZE > 1`` it initializes a process group and pins this
process to its local GPU; otherwise it is a no-op and the script runs exactly as the
old single-process path (``python train.py --config ...``).

    torchrun --nproc_per_node=N -m world_model.train --config configs/world_model/mug_h2.yaml
"""

from __future__ import annotations

import os

import torch
import torch.distributed as dist


def setup_distributed() -> tuple[torch.device, int, int]:
    """Initialize the process group from ``torchrun`` env vars if present.

    Returns ``(device, rank, world_size)``. With no ``torchrun`` launch (or
    ``WORLD_SIZE == 1``) this creates **no** process group and returns
    ``(cuda/cpu, 0, 1)`` — the single-process path is untouched.
    """
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    cuda = torch.cuda.is_available()
    if world_size > 1:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        # Multi-GPU launch but no usable CUDA means DDP would silently run on CPU (gloo) —
        # catastrophically slow and, on cloud GPUs, paying for hardware you never touch.
        # Almost always a torch CUDA build vs host NVIDIA driver mismatch. Fail loudly.
        if not cuda:
            raise RuntimeError(
                f"WORLD_SIZE={world_size} (multi-GPU) but torch.cuda.is_available() is False — "
                f"training would run on CPU via gloo. This is usually a torch CUDA-build / NVIDIA-"
                f"driver mismatch (e.g. a CUDA-13 torch on a host whose driver only supports CUDA 12). "
                f"Fix the torch build or the host driver; refusing to train on CPU."
            )
        dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        if rank == 0:
            print(f"[dist] world_size={world_size} cuda=True device_count={torch.cuda.device_count()} "
                  f"backend=nccl device={device}", flush=True)
        return device, rank, world_size
    device = torch.device("cuda" if cuda else "cpu")
    print(f"[dist] single process | cuda={cuda} device={device}", flush=True)
    return device, 0, 1


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_dist() -> bool:
    return dist.is_available() and dist.is_initialized()


def get_rank() -> int:
    return dist.get_rank() if is_dist() else 0


def get_world_size() -> int:
    return dist.get_world_size() if is_dist() else 1


def is_main() -> bool:
    return get_rank() == 0


def barrier() -> None:
    if is_dist():
        dist.barrier()


def rank0_print(*args, **kwargs) -> None:
    """``print`` only on rank 0 (avoids N-way duplicated logs)."""
    if is_main():
        print(*args, **kwargs)


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    """The underlying module, stripping a DDP wrapper if present (so EMA, checkpoint
    saving, and validation operate on un-prefixed ``state_dict`` keys)."""
    return model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
