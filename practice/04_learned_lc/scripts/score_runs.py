"""Score several runs' checkpoints on one sequence, as one table.

    python scripts/score_runs.py --seq DCC01 first_model exp2_precise exp2b_pair10 exp3_rotate exp4_cosine

Used to backfill val B (DCC01, unseen place) for runs trained before train.py
logged it. Uses last.pt: the checkpoint we would actually keep, since best.pt
is picked on val A and is optimistic there. Prints only; nothing is written.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

from eval_model import run_seq
from lc.config import resolve
from lc.model import PlaceNet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--seq", default="DCC01")
    ap.add_argument("--ckpt", default="last.pt")
    args = ap.parse_args()

    print(f"| run | epoch | all R@1 | same R@1 | reverse R@1 | all R@1% | F1max |")
    print(f"|---|---|---|---|---|---|---|")
    for name in args.runs:
        ckpt = torch.load(resolve("runs") / name / args.ckpt, weights_only=False)
        mc = ckpt["config"]["model"]
        model = PlaceNet(dim=mc["dim"], pretrained=False, gem_p=mc["gem_p"]).cuda()
        model.load_state_dict(ckpt["model"])
        cache = resolve(ckpt["config"]["data"]["cache"])
        *_, res = run_seq(model, cache, args.seq, 5.0, 30.0)
        print(f"| {name} | {ckpt['epoch']} | {res['all']['recall@1']:.3f} | {res['same']['recall@1']:.3f} | "
              f"{res['reverse']['recall@1']:.3f} | {res['all']['recall@1%']:.3f} | {res['all']['f1max']:.3f} |")


if __name__ == "__main__":
    main()
