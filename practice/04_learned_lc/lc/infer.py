"""Embed whole sequences with a trained model and retrieve nearest neighbors."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from lc.evaluate import yaw_of


class BevFiles(Dataset):
    def __init__(self, files: list[Path]):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return torch.from_numpy(np.load(self.files[i]))      # float16, cast on the GPU


def load_seq(cache: Path, seq: str) -> dict:
    """All keyframes of one sequence: BEV files, GT xy (float64), yaw, timestamps."""
    index = np.load(cache / seq / "index.npz")
    ts, poses = index["timestamps"], index["poses"]
    return {"files": [cache / seq / "bev" / f"{t}.npy" for t in ts],
            "xy": poses[:, :2, 3], "yaw": yaw_of(poses), "timestamps": ts}


@torch.no_grad()
def embed_files(model: torch.nn.Module, files: list[Path], device: str = "cuda",
                batch_size: int = 128, workers: int = 8, amp: bool = True) -> np.ndarray:
    """(N, D) float32 embeddings. Puts the model in eval mode: BatchNorm must use its
    running statistics here, not the statistics of whatever batch it is given."""
    was_training = model.training
    model.eval()
    out = []
    loader = DataLoader(BevFiles(files), batch_size=batch_size, num_workers=workers)
    for bev in loader:
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            out.append(model(bev.to(device, non_blocking=True).float()).float().cpu())
    model.train(was_training)
    return torch.cat(out).numpy()


@torch.no_grad()
def knn(query: np.ndarray, db: np.ndarray, top_n: int, mask: np.ndarray | None = None,
        device: str = "cuda") -> tuple[np.ndarray, np.ndarray]:
    """Brute-force L2 nearest neighbors. mask (Nq, Ndb) bool, True = allowed.

    Returns ranked (Nq, top_n) database indices (-1 where fewer were allowed)
    and score (Nq,) = distance to the top-1 (inf if none allowed)."""
    q = torch.from_numpy(query).to(device)
    d = torch.cdist(q, torch.from_numpy(db).to(device))
    if mask is not None:
        d = d.masked_fill(~torch.from_numpy(mask).to(device), float("inf"))
    k = min(top_n, d.shape[1])
    dist, idx = d.topk(k, dim=1, largest=False)
    idx = torch.where(torch.isfinite(dist), idx, torch.full_like(idx, -1))
    return idx.cpu().numpy(), dist[:, 0].cpu().numpy()


def time_gap_mask(timestamps: np.ndarray, min_gap_s: float = 30.0) -> np.ndarray:
    """(N, N) True where database frame j is >= min_gap_s older than query i
    (single-sequence protocol, same rule as evaluate.db_mask_fn). int64 ns."""
    ts = np.asarray(timestamps, dtype=np.int64)
    gap = np.int64(round(min_gap_s * 1e9))
    return ts[None, :] <= ts[:, None] - gap
