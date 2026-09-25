"""Crash-safe checkpointing (CLAUDE.md 5.2): atomic writes, keep the last N, auto-resume."""
import glob
import os

import torch


def save_checkpoint(state: dict, ckpt_dir: str, tag: str, keep: int = 3) -> str:
    os.makedirs(ckpt_dir, exist_ok=True)
    path = os.path.join(ckpt_dir, f"{tag}.pt")
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a crash mid-save never leaves a truncated checkpoint
    prefix = tag.split("_")[0]
    old = sorted(glob.glob(os.path.join(ckpt_dir, f"{prefix}_*.pt")))
    for stale in old[:-keep]:
        os.remove(stale)
    return path


def latest_checkpoint(ckpt_dir: str, prefix: str):
    found = sorted(glob.glob(os.path.join(ckpt_dir, f"{prefix}_*.pt")))
    return found[-1] if found else None


def load_checkpoint(path: str):
    return torch.load(path, map_location="cpu", weights_only=False)
