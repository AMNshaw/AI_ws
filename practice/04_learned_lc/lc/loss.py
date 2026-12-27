"""Batch-hard triplet loss with labels from GT distances.

Labels are made per pair inside the batch, not per frame:
    GT distance < pos_dist -> positive, > neg_dist -> negative, between -> ignored.
The PK group a frame was sampled in is not used: two positives of one anchor can
be up to 2 * pos_dist apart (ignored), and the GT matrix says so.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gt_masks(xy: torch.Tensor, pos_dist: float, neg_dist: float) -> tuple[torch.Tensor, torch.Tensor]:
    """(B, 2) GT positions -> boolean (B, B) positive and negative masks.

    xy must stay float64: UTM northing ~4e6 m, float32 spacing there is 0.5 m.
    """
    assert xy.dtype == torch.float64, "GT positions must be float64 (UTM)"
    d = torch.cdist(xy, xy)
    eye = torch.eye(len(xy), dtype=torch.bool, device=xy.device)
    pos = (d < pos_dist) & ~eye
    neg = d > neg_dist
    return pos, neg


def embedding_dist(emb: torch.Tensor) -> torch.Tensor:
    """Pairwise L2 distance of unit vectors, sqrt(2 - 2 cos), in [0, 2].

    Written out instead of torch.cdist so the diagonal (distance 0) has a
    clamped, finite gradient instead of the infinite slope of sqrt at 0.
    """
    sim = emb @ emb.T
    return torch.sqrt(torch.clamp(2.0 - 2.0 * sim, min=1e-12))


def batch_hard_triplet(emb: torch.Tensor, pos: torch.Tensor, neg: torch.Tensor,
                       margin: float = 0.2) -> tuple[torch.Tensor, dict]:
    """For every frame as anchor: farthest positive vs nearest negative.

    loss_i = max(0, d(i, hardest pos) - d(i, hardest neg) + margin), averaged
    over anchors that have at least one positive and one negative.
    """
    emb = emb.float()                       # AMP: compute distances in fp32
    d = embedding_dist(emb)
    d_pos = torch.where(pos, d, torch.full_like(d, -1.0)).max(dim=1).values
    d_neg = torch.where(neg, d, torch.full_like(d, 9.0)).min(dim=1).values
    valid = pos.any(dim=1) & neg.any(dim=1)
    per_anchor = F.relu(d_pos - d_neg + margin)[valid]
    loss = per_anchor.mean() if valid.any() else emb.sum() * 0.0
    with torch.no_grad():
        stats = {
            "active": (per_anchor > 0).float().mean().item() if valid.any() else 0.0,  # anchors still violating
            "d_pos_mean": d[pos].mean().item() if pos.any() else float("nan"),
            "d_neg_mean": d[neg].mean().item() if neg.any() else float("nan"),
            "d_hard_pos": d_pos[valid].mean().item() if valid.any() else float("nan"),
            "d_hard_neg": d_neg[valid].mean().item() if valid.any() else float("nan"),
            "valid": int(valid.sum()),
        }
    return loss, stats
