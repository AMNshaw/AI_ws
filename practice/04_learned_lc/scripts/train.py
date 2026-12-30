"""Train the BEV place-recognition model (ROADMAP stage 3).

    python scripts/train.py --exp first_model                 # full run
    python scripts/train.py --exp overfit --overfit 300       # debug step 1: one fixed batch
    python scripts/train.py --exp smoke --max-steps 50        # quick end-to-end check

Run with the torch venv and without ROS's PYTHONPATH:
    PYTHONPATH= ~/AI_ws/venv_dl/bin/python scripts/train.py ...

Outputs in runs/<exp>/: config.yaml, tb/ (TensorBoard), metrics.jsonl (one line
per epoch), last.pt, best.pt (best val Recall@1 over all revisits of the
single-sequence val drive).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from lc.augment import random_rotate
from lc.config import load_config, resolve
from lc.dataset import BevDataset, LabelPool, PKSampler
from lc.evaluate import evaluate, format_table, gt_cross_session, gt_revisits
from lc.infer import embed_files, knn, load_seq, time_gap_mask
from lc.loss import batch_hard_triplet, gt_masks
from lc.bevplace import build_model


def place_of(seq: str) -> str:
    return seq.rstrip("0123456789")


class CrossSessionVal:
    """Queries (e.g. KAIST03) retrieve from a database of other drives (KAIST01/02).
    GT and file lists are built once; each call only embeds and searches."""

    def __init__(self, cache: Path, query: list[str], database: list[str], true_dist: float):
        def merge(seqs):
            parts = [load_seq(cache, s) for s in seqs]
            return {k: (sum((p[k] for p in parts), []) if k == "files" else np.concatenate([p[k] for p in parts]))
                    for k in parts[0]}
        self.q, self.db, self.true_dist = merge(query), merge(database), true_dist
        self.gt = gt_cross_session(self.q["xy"], self.q["yaw"], self.db["xy"], self.db["yaw"], true_dist)
        self.k_1pct = max(1, int(np.ceil(0.01 * len(self.db["xy"]))))

    def __call__(self, model, workers: int, amp: bool) -> dict:
        eq = embed_files(model, self.q["files"], workers=workers, amp=amp)
        ed = embed_files(model, self.db["files"], workers=workers, amp=amp)
        ranked, score = knn(eq, ed, top_n=self.k_1pct)
        return evaluate(ranked, score, self.q["xy"], self.gt, self.true_dist,
                        db_xy=self.db["xy"], k_1pct=self.k_1pct)


class SingleSeqVal:
    """Loops inside one unseen drive (same protocol as the DCC01 test): query i
    retrieves frames of the same drive recorded >= min_gap_s earlier."""

    def __init__(self, cache: Path, seq: str, true_dist: float, min_gap_s: float):
        self.d, self.true_dist = load_seq(cache, seq), true_dist
        self.gt = gt_revisits(self.d["xy"], self.d["yaw"], self.d["timestamps"], true_dist, min_gap_s)
        self.mask = time_gap_mask(self.d["timestamps"], min_gap_s)
        self.k_1pct = max(1, int(np.ceil(0.01 * len(self.d["xy"]))))

    def __call__(self, model, workers: int, amp: bool) -> dict:
        e = embed_files(model, self.d["files"], workers=workers, amp=amp)
        ranked, score = knn(e, e, top_n=self.k_1pct, mask=self.mask)
        return evaluate(ranked, score, self.d["xy"], self.gt, self.true_dist, k_1pct=self.k_1pct)


def scalars(res: dict) -> dict:
    out = {}
    for sub in ("all", "same", "reverse"):
        for m in ("recall@1", "recall@1%", "f1max"):
            out[f"{sub}/{m}"] = res[sub][m]
    return out


def make_schedule(opt, cfg, steps_per_epoch: int):
    """Learning-rate multiplier per optimizer step (same factor for both groups).

    constant: 1. cosine: from 1 down to lr_min_ratio over all epochs,
    0.5 * (1 + cos(pi * t)) with t = step / total_steps. Late in training the
    steps get small, so the weights stop hopping between epochs and the last
    epoch ends near a minimum instead of wherever the noise left it.
    """
    kind = getattr(cfg.train, "lr_schedule", "constant")
    if kind == "constant":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda k: 1.0)
    if kind != "cosine":
        raise ValueError(f"unknown lr_schedule {kind}")
    total = cfg.train.epochs * steps_per_epoch
    lo = getattr(cfg.train, "lr_min_ratio", 0.01)
    return torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: lo + (1 - lo) * 0.5 * (1 + math.cos(math.pi * min(k, total) / total)))


def train_step(model, opt, scaler, batch, cfg, device):
    bev = batch["bev"].to(device, non_blocking=True).float()
    if getattr(cfg.train, "rotate", False):
        bev, _ = random_rotate(bev)          # labels stay: same place, other heading
    pos, neg = gt_masks(batch["xy"].to(device), cfg.labels.pos_dist, cfg.labels.neg_dist)
    with torch.autocast("cuda", dtype=torch.float16, enabled=cfg.train.amp):
        emb = model(bev)
    loss, stats = batch_hard_triplet(emb, pos, neg, cfg.train.margin)   # fp32 inside
    opt.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.step(opt)
    scaler.update()
    stats["loss"] = loss.item()
    stats["gem_p"] = model.pool.p.item() if hasattr(model, "pool") else 0.0   # PlaceNet only
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--exp", required=True, help="run name, outputs in runs/<exp>/")
    ap.add_argument("--overfit", type=int, default=0, help="train N steps on one fixed batch, then stop")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N steps (smoke test)")
    ap.add_argument("--epochs", type=int, help="override train.epochs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.epochs:
        cfg.train.epochs = cfg._raw["train"]["epochs"] = args.epochs
    run = resolve("runs") / args.exp
    if (run / "last.pt").exists():
        sys.exit(f"{run} already holds a trained model: use another --exp, or delete that folder first")
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump({**cfg._raw, "args": vars(args)}, sort_keys=False))
    torch.manual_seed(cfg.train.seed)
    device = "cuda"
    cache = resolve(cfg.data.cache)

    # data: one label file per place of the train split (built by build_labels.py)
    suffix = getattr(cfg.labels, "suffix", "") or ""
    names = sorted({f"train_{place_of(s)}{suffix}" for s in cfg.splits.train})
    pool = LabelPool(cache, names)
    pair = getattr(cfg.train, "pair_dist", None)
    sampler = PKSampler(pool, cfg.train.P, cfg.train.K, seed=cfg.train.seed,
                        use_same_pass=cfg.train.use_same_pass,
                        pair_dist=tuple(pair) if pair else None)
    loader = DataLoader(BevDataset(cache, pool), batch_sampler=sampler, num_workers=cfg.train.workers,
                        pin_memory=True, persistent_workers=True)
    print(f"train: {len(pool)} frames from {pool.seqs}, {len(sampler.eligible)} eligible anchors, "
          f"{len(sampler)} batches/epoch of {cfg.train.P}x{cfg.train.K}, labels {names}, pairs {pair}")

    model = build_model(cfg.model).to(device)
    opt = torch.optim.AdamW(model.param_groups(cfg.train.lr_backbone, cfg.train.lr_head),
                            weight_decay=cfg.train.weight_decay)
    scaler = torch.amp.GradScaler(enabled=cfg.train.amp)
    sched = make_schedule(opt, cfg, steps_per_epoch=len(sampler))
    tb = SummaryWriter(run / "tb")

    if args.overfit:
        # Debug step 1: the same 64 frames every step. Loss must go to ~0, else the
        # data / loss / optimizer wiring is broken.
        batch = next(iter(loader))
        model.train()
        for step in range(args.overfit):
            s = train_step(model, opt, scaler, batch, cfg, device)
            for k, v in s.items():
                tb.add_scalar(f"overfit/{k}", v, step)
            if step % 25 == 0 or step == args.overfit - 1:
                print(f"step {step:4d}  loss {s['loss']:.4f}  active {s['active']:.2f}  "
                      f"d_pos {s['d_pos_mean']:.3f}  d_neg {s['d_neg_mean']:.3f}  "
                      f"hard pos {s['d_hard_pos']:.3f}  hard neg {s['d_hard_neg']:.3f}")
        # The same batch in eval mode: BatchNorm switches from batch statistics to
        # running statistics. A large gap here is the train/eval BN pitfall.
        model.eval()
        with torch.no_grad():
            pos, neg = gt_masks(batch["xy"].to(device), cfg.labels.pos_dist, cfg.labels.neg_dist)
            loss_eval, se = batch_hard_triplet(model(batch["bev"].to(device).float()), pos, neg, cfg.train.margin)
        print(f"eval mode on the same batch: loss {loss_eval.item():.4f}  "
              f"d_pos {se['d_pos_mean']:.3f}  d_neg {se['d_neg_mean']:.3f}")
        tb.close()
        return

    val = SingleSeqVal(cache, cfg.val.single, cfg.val.true_dist, cfg.val.min_gap_s)
    xval = CrossSessionVal(cache, cfg.val.cross_query, cfg.val.cross_database, cfg.val.true_dist)
    # Val B: loops of a place the training set never saw (DCC01, a development set
    # since its test result was looked at). Reported only; best.pt still follows val A,
    # so checkpoint picking does not lean on the unseen place too.
    unseen = getattr(cfg.val, "single_unseen", None)
    uval = SingleSeqVal(cache, unseen, cfg.val.true_dist, cfg.val.min_gap_s) if unseen else None
    vals = [("val", val), ("val_cross", xval)] + ([("val_unseen", uval)] if uval else [])
    for name, v in vals:
        g = v.gt
        print(f"{name}: revisits {int(g['is_revisit'].sum())} (same {int((g['direction'] == 1).sum())}, "
              f"reverse {int((g['direction'] == 2).sum())})")

    def validate(epoch):
        out = {}
        for name, v in vals:
            out[name] = v(model, cfg.train.workers, cfg.train.amp)
            for k, x in scalars(out[name]).items():
                tb.add_scalar(f"{name}/{k}", x, epoch)
        return out

    def print_tables(head):
        print(f"{head}, val {cfg.val.single} single-sequence\n" + format_table(allres["val"]))
        print(f"val_cross {cfg.val.cross_query} -> {cfg.val.cross_database}\n" + format_table(allres["val_cross"]))
        if uval:
            print(f"val_unseen {unseen} single-sequence\n" + format_table(allres["val_unseen"]))

    allres = validate(0)                                         # epoch 0 = before training
    res = allres["val"]
    print_tables("epoch 0 (before training)")
    best, step = res["all"]["recall@1"], 0
    log = open(run / "metrics.jsonl", "a")

    for epoch in range(1, cfg.train.epochs + 1):
        sampler.set_epoch(epoch)
        model.train()
        t0, acc = time.time(), []
        for batch in loader:
            s = train_step(model, opt, scaler, batch, cfg, device)
            s["lr_backbone"] = opt.param_groups[0]["lr"]
            sched.step()                            # per step, so the decay is smooth
            acc.append(s)
            step += 1
            if step % cfg.train.log_every == 0:
                for k, v in s.items():
                    tb.add_scalar(f"train/{k}", v, step)
            if args.max_steps and step >= args.max_steps:
                break
        t_train = time.time() - t0
        # Small training sets need many short epochs; validate only every few of them.
        every = getattr(cfg.train, "val_every", 1)
        if epoch % every and epoch != cfg.train.epochs and not args.max_steps:
            continue
        allres = validate(epoch)
        res, xres = allres["val"], allres["val_cross"]
        t_val = time.time() - t0 - t_train
        mean = {k: float(np.nanmean([a[k] for a in acc])) for k in acc[0]}
        r1 = res["all"]["recall@1"]
        ckpt = {"model": model.state_dict(), "epoch": epoch, "step": step, "config": cfg._raw}
        torch.save(ckpt, run / "last.pt")
        if r1 > best:
            best = r1
            torch.save(ckpt, run / "best.pt")
        log.write(json.dumps({"epoch": epoch, "step": step, "train": mean, "val": scalars(res),
                              **{n: scalars(r) for n, r in allres.items() if n != "val"},
                              "t_train_s": t_train, "t_val_s": t_val}) + "\n")
        log.flush()
        print(f"epoch {epoch:3d}  lr {opt.param_groups[0]['lr']:.2e}  loss {mean['loss']:.4f}  d_pos {mean['d_pos_mean']:.3f}  "
              f"d_neg {mean['d_neg_mean']:.3f}  p {mean['gem_p']:.2f}  | val R@1 all {r1:.3f}  "
              f"same {res['same']['recall@1']:.3f}  reverse {res['reverse']['recall@1']:.3f}  "
              f"| cross {xres['all']['recall@1']:.3f}"
              + (f"  | unseen {allres['val_unseen']['all']['recall@1']:.3f} "
                 f"rev {allres['val_unseen']['reverse']['recall@1']:.3f}" if uval else "")
              + f"  | best {best:.3f}  ({t_train:.0f}s + {t_val:.0f}s)")
        if args.max_steps and step >= args.max_steps:
            break
    print_tables("last epoch")
    tb.close()


if __name__ == "__main__":
    main()
