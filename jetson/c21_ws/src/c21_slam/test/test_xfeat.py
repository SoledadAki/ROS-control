import os

import numpy as np
import pytest

from c21_slam import xfeat as X

MODEL = os.path.join(os.path.dirname(__file__), '..', 'models', 'xfeat_320x224.onnx')
REF = MODEL[:-5] + '.ref.npz'


def test_space_to_depth_layout():
    g = np.arange(16 * 24, dtype=np.float32).reshape(16, 24)
    u = X.space_to_depth8(g)
    assert u.shape == (64, 2, 3)
    for y, x, i, j in [(0, 0, 0, 0), (1, 2, 3, 5), (1, 1, 7, 7)]:
        assert u[i * 8 + j, y, x] == g[8 * y + i, 8 * x + j]


def test_heatmap_layout_and_softmax():
    lg = np.full((65, 2, 3), -50.0, np.float32)
    lg[3 * 8 + 5, 1, 2] = 50.0
    kh = X.kpts_heatmap(lg)
    assert kh.shape == (16, 24)
    assert kh[8 + 3, 16 + 5] == pytest.approx(1.0)
    assert kh.sum() == pytest.approx(1 + 5 * 64 / 65, abs=1e-3)   # uniform cells keep 64/65


def test_nms_keeps_local_max():
    h = np.zeros((20, 20), np.float32)
    h[5, 7], h[5, 8], h[15, 15] = 0.5, 0.4, 0.03
    p = X.nms(h)
    assert p.tolist() == [[7, 5]]


def test_interpolation_matches_constants_and_ramps():
    m = np.ones((2, 6, 8), np.float32)
    ramp = np.tile(np.arange(8, dtype=np.float32), (6, 1))
    m[1] = ramp
    H, W = 48, 64
    pts = np.array([[31.5, 24.0], [20.0, 24.0]], np.float32)
    for f in (X.sample_bilinear, X.sample_bicubic):
        v = f(m, pts, H, W)
        assert v.shape == (2, 2)
        assert v[:, 0] == pytest.approx([1, 1], abs=1e-5)
        if f is X.sample_bilinear:
            assert v[:, 1] == pytest.approx(X._src(pts[:, 0], W, 8), abs=1e-4)


def test_zero_padding_at_border():
    m = np.ones((1, 4, 4), np.float32)
    v = X.sample_bilinear(m, np.array([[0.0, 0.0]], np.float32), 32, 32)
    assert v[0, 0] == pytest.approx(0.25, abs=1e-6)


def test_compress_roundtrip():
    a = np.random.rand(7, 64).astype(np.float32)
    b = X.compress_mat(a)
    assert b[-4:] == (5).to_bytes(4, 'little')
    assert np.array_equal(X.uncompress_mat(b), a)


@pytest.mark.skipif(not (os.path.exists(MODEL) and os.path.exists(REF)), reason='model or torch reference not exported')
def test_matches_torch_reference():
    ref = np.load(REF)
    xf = X.XFeat(MODEL, top_k=500)
    g = X.preprocess(ref['img'], xf.W, xf.H)
    assert np.abs(g - ref['x'][0, 0]).max() < 1e-3
    f, k, h = xf.run(ref['x'][0, 0])
    assert np.abs(f - ref['feats'][0]).max() < 1e-2
    assert np.abs(k - ref['logits'][0]).max() < 1e-2
    assert np.abs(h - ref['heat'][0]).max() < 1e-3
    pts, sc, desc = xf.detect(ref['img'])
    rk, rd = ref['kpts'], ref['desc']
    assert abs(len(pts) - len(rk)) <= 5
    # same keypoints (up to near-tie reordering) with the same descriptors
    d = np.linalg.norm(pts[:, None] - rk[None], axis=2)
    j = d.argmin(1)
    hit = d[np.arange(len(pts)), j] < 0.01
    assert hit.mean() > 0.97
    cos = (desc[hit] * rd[j[hit]]).sum(1)
    assert np.median(cos) > 0.999 and cos.min() > 0.98
