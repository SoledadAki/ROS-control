import math

import numpy as np

from c21_slam.rgbd_tools import filter_scan, mask_people, person_point, register_depth, scale_k

KD = np.array([[400.0, 0.0, 319.5], [0.0, 400.0, 239.5], [0.0, 0.0, 1.0]])
I3, Z3 = np.eye(3), np.zeros(3)


def test_scale_k_half():
    k = scale_k(KD, 0.5, 0.5)
    assert k[0, 0] == 200.0 and k[1, 1] == 200.0
    assert abs(k[0, 2] - 159.5) < 1e-9 and abs(k[1, 2] - 119.5) < 1e-9


def test_register_identity_flat_wall():
    d = np.full((480, 640), 2.0, np.float32)
    out = register_depth(d, KD, scale_k(KD, 0.5, 0.5), I3, Z3, (240, 320))
    assert out.shape == (240, 320)
    assert np.all(np.abs(out - 2.0) < 1e-6)


def test_register_nearest_wins_and_shift():
    d = np.zeros((480, 640), np.float32)
    d[200:280, 280:360] = 3.0                     # far patch
    d[230:250, 310:330] = 1.0                     # near patch in front of it
    out = register_depth(d, KD, KD, I3, Z3, (480, 640))
    assert out[240, 320] == 1.0 and out[210, 290] == 3.0 and out[100, 100] == 0.0
    # colour camera 0.1 m to the right of the depth camera: point at x=0 appears left of centre
    out = register_depth(d, KD, KD, I3, np.array([-0.1, 0.0, 0.0]), (480, 640))
    u = np.nonzero(out[240] == 1.0)[0].mean()
    assert abs(u - (319.5 - 400.0 * 0.1 / 1.0)) < 2.0


def test_register_stride_fills_half_size():
    d = np.full((480, 640), 2.0, np.float32)
    out = register_depth(d, KD, scale_k(KD, 0.5, 0.5), I3, Z3, (240, 320), stride=2)
    assert (out > 0).mean() > 0.99 and np.all(np.abs(out[out > 0] - 2.0) < 1e-6)


def test_register_max_range():
    d = np.full((480, 640), 5.0, np.float32)
    d[:, :320] = 2.0
    out = register_depth(d, KD, KD, I3, Z3, (480, 640), max_range=3.5)
    assert np.all(out[:, :320] == 2.0) and np.all(out[:, 330:] == 0.0)


def test_mask_people_keeps_wall():
    d = np.full((240, 320), 4.0, np.float32)
    d[60:240, 140:180] = 1.5                      # person, box a bit wider than the body
    found = mask_people(d, [[130, 50, 190, 240, 0.9]])
    assert len(found) == 1 and abs(found[0][1] - 1.65) < 1e-6
    assert np.all(d[60:240, 140:180] == 0.0)
    assert np.all(d[60:240, 125:135] == 4.0)      # wall beside the person inside the box kept
    assert np.all(d[:, :100] == 4.0)


def test_mask_people_empty_box():
    d = np.zeros((240, 320), np.float32)
    assert mask_people(d, [[10, 10, 50, 50, 0.9]]) == []


def test_person_point_centre():
    p = person_point(319.5, 2.0, KD)
    assert np.allclose(p, [0.0, 0.0, 2.0])


def test_filter_scan():
    n = 360
    r = np.full(n, 3.0, np.float32)
    r[0] = 0.1                                     # chassis
    inc = 2 * math.pi / n
    # person at 2 m straight ahead (angle 0 is index 0 with angle_min 0) -> use angle_min -pi
    r = np.full(n, 3.0, np.float32)
    r[180] = 2.0                                   # angle 0 with angle_min = -pi
    r[10] = 0.1
    out = filter_scan(r, -math.pi, inc, [(2.0, 0.0)])
    assert np.isinf(out[180]) and np.isinf(out[10])
    assert out[90] == 3.0 and out[270] == 3.0
    assert np.isfinite(out).sum() == n - 2
    assert r[180] == 2.0                           # input untouched
