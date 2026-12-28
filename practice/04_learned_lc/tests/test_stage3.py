"""Stage 3 building blocks: loss labels, batch-hard, GeM, model shapes, PK sampler."""
import numpy as np
import pytest
import torch

from lc.config import resolve
from lc.loss import batch_hard_triplet, embedding_dist, gt_masks
from lc.model import GeM, PlaceNet

CACHE = resolve("cache")


def unit(v):
    v = torch.tensor(v, dtype=torch.float32)
    return v / v.norm(dim=-1, keepdim=True)


def test_gt_masks_ignore_zone_and_float64():
    xy = torch.tensor([[0.0, 0.0], [9.6, 0.0], [-7.7, 0.0], [57.0, 0.0]], dtype=torch.float64)
    xy += torch.tensor([353000.0, 4026000.0], dtype=torch.float64)   # UTM-sized
    pos, neg = gt_masks(xy, 10.0, 25.0)
    assert pos[0, 1] and pos[0, 2] and not pos[0, 0]
    assert not pos[1, 2] and not neg[1, 2]      # 17.3 m apart: ignored
    assert neg[0, 3] and neg[3, 1]
    with pytest.raises(AssertionError):
        gt_masks(xy.float(), 10.0, 25.0)


def test_batch_hard_hand_example():
    # anchor 0; positives at embedding distance 0.3 and 0.9; negatives at 0.7 and 1.4
    # -> loss for anchor 0 = max(0, 0.9 - 0.7 + 0.2) = 0.4
    # Unit vector at chord distance d from e0: cos = 1 - d^2/2, each in its own plane.
    rows = [[1.0, 0, 0, 0, 0]]
    for k, d in enumerate([0.3, 0.9, 0.7, 1.4]):
        c = 1 - d * d / 2
        v = [c, 0, 0, 0, 0]
        v[k + 1] = (1 - c * c) ** 0.5
        rows.append(v)
    emb = torch.tensor(rows)
    dist = embedding_dist(emb)
    assert torch.allclose(dist[0, 1:], torch.tensor([0.3, 0.9, 0.7, 1.4]), atol=1e-5)
    pos = torch.zeros(5, 5, dtype=torch.bool)
    neg = torch.zeros(5, 5, dtype=torch.bool)
    pos[0, [1, 2]] = True
    neg[0, [3, 4]] = True               # only anchor 0 is valid
    loss, stats = batch_hard_triplet(emb, pos, neg, margin=0.2)
    assert stats["valid"] == 1
    assert loss.item() == pytest.approx(0.4, abs=1e-5)


def test_batch_hard_zero_when_separated_and_grad_finite():
    emb = unit([[1, 0.01], [1, -0.01], [-1, 0.01], [-1, -0.01]]).requires_grad_()
    xy = torch.tensor([[0, 0], [1, 0], [100, 0], [101, 0]], dtype=torch.float64)
    pos, neg = gt_masks(xy, 10, 25)
    loss, _ = batch_hard_triplet(emb, pos, neg)
    assert loss.item() == 0.0
    emb2 = unit([[1, 0], [0, 1], [1, 0.1], [0, 1.1]]).requires_grad_()   # wrong pairing
    loss2, _ = batch_hard_triplet(emb2, pos, neg)
    loss2.backward()
    assert loss2.item() > 0 and torch.isfinite(emb2.grad).all()


def test_gem_between_mean_and_max():
    x = torch.tensor([1.0, 1.0, 1.0, 9.0]).view(1, 1, 2, 2)
    assert GeM(1.0)(x).item() == pytest.approx(3.0)
    assert GeM(3.0)(x).item() == pytest.approx(183 ** (1 / 3), rel=1e-5)   # (1+1+1+729)/4 = 183 -> 5.68
    # large p -> max; exact value 9 * 4^(-1/p). p = 50 would overflow fp32 (9^50 ~ 5e47).
    assert GeM(20.0)(x).item() == pytest.approx(9.0 * 4 ** (-1 / 20), rel=1e-5)


def test_model_shapes_unit_norm_and_conv1():
    m = PlaceNet(pretrained=False).eval()
    with torch.no_grad():
        out = m(torch.rand(2, 3, 200, 200))
        fmap = m.backbone(torch.rand(1, 3, 200, 200))
    assert out.shape == (2, 256)
    assert torch.allclose(out.norm(dim=1), torch.ones(2), atol=1e-5)
    assert fmap.shape == (1, 512, 7, 7)
    w = m.backbone[0].weight
    assert torch.equal(w[:, 0], w[:, 1]) and torch.equal(w[:, 1], w[:, 2])


@pytest.mark.skipif(not (CACHE / "labels" / "train_KAIST.npz").exists(), reason="needs build_labels")
def test_pk_sampler_on_real_labels():
    from lc.dataset import LabelPool, PKSampler
    pool = LabelPool(CACHE, ["train_KAIST"])
    s = PKSampler(pool, P=16, K=4, seed=1)
    batches = list(s)[:50]
    for b in batches:
        assert len(b) == 64 and len(set(b)) == 64
        xy = pool.xy[np.array(b)]
        anchors = xy[::4]
        d = np.linalg.norm(anchors[:, None] - anchors[None], axis=-1)
        assert d[np.triu_indices(16, 1)].min() > 25.0
        g = xy.reshape(16, 4, 2)
        assert np.linalg.norm(g[:, 1:] - g[:, :1], axis=-1).max() < 10.0
        for k in range(16):           # never a same-pass positive (use_same_pass=False)
            a, ps = b[4 * k], b[4 * k + 1: 4 * k + 4]
            for p in ps:
                assert pool.seq_id[p] != pool.seq_id[a] or \
                    abs(int(pool.timestamps[p]) - int(pool.timestamps[a])) >= 30 * 10**9
    s.set_epoch(1)
    assert list(s)[0] != batches[0]


@pytest.mark.skipif(not (CACHE / "labels" / "train_KAIST_p5_n10.npz").exists(),
                    reason="needs build_labels --config configs/exp2_precise.yaml")
def test_pk_sampler_pairs_hard_negatives():
    from lc.dataset import LabelPool, PKSampler
    from lc.loss import gt_masks
    pool = LabelPool(CACHE, ["train_KAIST_p5_n10"])
    s = PKSampler(pool, P=16, K=4, seed=2, pair_dist=(20.0, 35.0))
    for b in list(s)[:50]:
        assert len(b) == 64 and len(set(b)) == 64
        xy = pool.xy[np.array(b)]
        a = xy[::4]
        d_pair = np.linalg.norm(a[0::2] - a[1::2], axis=1)
        assert ((d_pair >= 20.0) & (d_pair <= 35.0)).all()
        pos, neg = gt_masks(torch.from_numpy(xy), 5.0, 10.0)
        g = np.arange(64) // 4
        partner = (g[:, None] // 2 == g[None] // 2) & (g[:, None] != g[None])
        assert neg.numpy()[partner].all()        # partner group: all negatives, none ignored


def test_random_rotate_matches_rot90_and_keeps_values():
    import torch.nn.functional as F
    from lc.augment import random_rotate
    g = torch.Generator().manual_seed(0)
    x = (torch.rand(1, 3, 20, 20, generator=g) > 0.7).float() * torch.rand(1, 3, 20, 20, generator=g)
    th = torch.tensor([[[0.0, -1.0, 0.0], [1.0, 0.0, 0.0]]])          # the 90 deg case of random_rotate
    y = F.grid_sample(x, F.affine_grid(th, list(x.shape), align_corners=False),
                      mode="nearest", align_corners=False)
    assert torch.equal(y, torch.rot90(x, 1, dims=(2, 3)))
    out, deg = random_rotate(x.repeat(16, 1, 1, 1), generator=g)
    assert out.shape == (16, 3, 20, 20) and deg.abs().max() <= 180
    assert set(out.unique().tolist()) <= set(x.unique().tolist())      # nearest: no blended values
