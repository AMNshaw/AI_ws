"""Build positive / non-negative labels from the cached index files.

    python scripts/build_labels.py                       # train split, one file per place
    python scripts/build_labels.py --seqs DCC01 --name DCC_sanity

Output: cache/labels/<name>.npz (format: lc/labels.py). Default names are
train_<PLACE><labels.suffix>, e.g. train_KAIST pools the KAIST train drives.
Run preprocess first.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from lc.config import load_config, resolve
from lc.labels import build_pool_labels


def place_of(seq: str) -> str:
    return seq.rstrip("0123456789")


def label_suffix(cfg) -> str:
    """"" for the base thresholds, else e.g. "_p5_n10", so experiments with other
    thresholds do not overwrite the base label files."""
    return getattr(cfg.labels, "suffix", "") or ""


def summarize(name: str, lab: dict):
    n = len(lab["seq_id"])
    n_pos = np.diff(lab["pos_ptr"])
    has_cross = np.zeros(n, dtype=bool)
    for i in range(n):
        p = lab["pos_idx"][lab["pos_ptr"][i]:lab["pos_ptr"][i + 1]]
        has_cross[i] = np.any(lab["seq_id"][p] != lab["seq_id"][i])
    print(
        f"  {name}: {n} frames from {lab['seqs'].tolist()}; positives per frame "
        f"median {np.median(n_pos):.0f}, max {n_pos.max()}; "
        f"no positive: {np.sum(n_pos == 0)}; with a cross-sequence positive: {has_cross.sum()}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--seqs", nargs="*", help="pool exactly these (default: train split by place)")
    ap.add_argument("--name", help="output name, required with --seqs")
    args = ap.parse_args()
    cfg = load_config(args.config)
    cache = resolve(cfg.data.cache)

    if args.seqs:
        if not args.name:
            ap.error("--seqs needs --name")
        pools = {args.name: args.seqs}
    else:
        pools = {}
        for s in cfg.splits.train:
            pools.setdefault(f"train_{place_of(s)}{label_suffix(cfg)}", []).append(s)

    (cache / "labels").mkdir(parents=True, exist_ok=True)
    for name, seqs in pools.items():
        if len({place_of(s) for s in seqs}) > 1:
            sys.exit(f"{name}: sequences from different places share no coordinate frame: {seqs}")
        lab = build_pool_labels(cache, seqs, cfg.labels.pos_dist, cfg.labels.neg_dist)
        np.savez(cache / "labels" / f"{name}.npz", **lab)
        summarize(name, lab)


if __name__ == "__main__":
    main()
