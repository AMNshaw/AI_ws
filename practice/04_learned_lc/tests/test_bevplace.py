"""BEVPlace++ rewrite: same output as the authors' network, and heading invariance."""
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from lc.bevplace import SIZE, BEVPlace, NetVLAD, bevplace_image

WEIGHTS = Path(__file__).resolve().parents[1] / "runs/bevplace_kitti/model_best.pth.tar"


def scene(n=20000, seed=0):
    rng = np.random.default_rng(seed)
    walls = [np.stack([x + rng.normal(0, .05, n // 20), y + rng.uniform(-6, 6, n // 20), rng.uniform(-1, 6, n // 20)], 1)
             for x, y in rng.uniform(-30, 30, (20, 2))]
    return np.concatenate(walls)


def test_image_layout_and_scale():
    # one 4 m tall pole ahead-left: x forward is up, y left is left
    z = np.arange(-1, 3, 0.1)
    img = bevplace_image(np.stack([np.full_like(z, 20.1), np.full_like(z, 10.1), z], 1))
    assert img.shape == (SIZE, SIZE) and img.dtype == np.uint8 and img.max() == 255
    assert np.argwhere(img).tolist() == [[SIZE // 2 - 50, SIZE // 2 - 25]]
    assert bevplace_image(np.zeros((0, 4))).sum() == 0


def test_netvlad_matches_definition():
    torch.manual_seed(0)
    m, x = NetVLAD(8, 16), F.normalize(torch.randn(2, 16, 5, 6), dim=1)
    a, f = m.conv(x).flatten(2).softmax(1), x.flatten(2)
    want = torch.stack([torch.stack([(a[b, k] * (f[b] - m.centroids[k][:, None])).sum(1) for k in range(8)]) for b in range(2)])
    want = F.normalize(F.normalize(want, dim=2).flatten(1), dim=1)
    assert torch.allclose(m(x), want, atol=1e-6)


@pytest.mark.skipif(not WEIGHTS.exists(), reason="KITTI weights not downloaded")
def test_heading_change_moves_descriptor_less_than_place_change():
    net = BEVPlace(WEIGHTS).eval()
    p, other = scene(seed=0), scene(seed=1)
    a = np.radians(162.0)
    turned = p @ np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]])
    with torch.no_grad():
        e = net(torch.from_numpy(np.stack([bevplace_image(q) for q in (p, turned, other)]))[:, None])
    assert torch.allclose(e.norm(dim=1), torch.ones(3), atol=1e-5)
    assert (e[0] - e[1]).norm() < 0.7 * (e[0] - e[2]).norm()
