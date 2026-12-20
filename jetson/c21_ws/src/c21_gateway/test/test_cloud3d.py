import numpy as np

from c21_gateway.cloud3d import (T_CHUNK, T_GRAPH, CloudMap, encode_chunk, encode_graph, node_points, parse,
                                 quat_to_rot)

K = [[100.0, 0, 40.0], [0, 100.0, 30.0], [0, 0, 1]]
# optical frame (z forward, x right, y down) -> base (x forward, y left, z up), camera 0.2 m up
R_OPT = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], float)


def test_flat_wall_lands_in_front_of_base_with_colour():
    depth = np.full((60, 80), 2000, np.uint16)
    depth[:, :8] = 0                                  # invalid column strip
    bgr = np.zeros((60, 80, 3), np.uint8)
    bgr[..., 2] = 200                                 # red in BGR
    xyz, rgb = node_points(bgr, depth, K, R_OPT, [0, 0, 0.2], step=2, voxel=0.05)
    assert len(xyz) > 50
    assert np.all(np.abs(xyz[:, 0] - 2000) <= 1)      # 2 m ahead
    assert xyz[:, 2].max() <= 200 + 2000 * 30 / 100 + 1 and xyz[:, 2].min() >= 200 - 2000 * 30 / 100 - 1
    assert xyz[:, 1].max() < 2000 * 40 / 100 - 2000 * 7 / 100   # invalid left image strip = +y side gone
    assert (rgb == [200, 0, 0]).all()
    # one point per 5 cm voxel (mm rounding may move a few across a voxel border)
    keys = np.floor(xyz / 50.0).astype(int)
    assert len(np.unique(keys, axis=0)) > 0.9 * len(keys)
    dense, _ = node_points(bgr, depth, K, R_OPT, [0, 0, 0.2], step=2, voxel=0.001)
    assert len(dense) > 1.3 * len(xyz)            # 4 cm pixel spacing at 2 m


def test_range_limits():
    depth = np.full((60, 80), 5000, np.uint16)
    xyz, _ = node_points(np.zeros((30, 40, 3), np.uint8), depth, K, R_OPT, [0, 0, 0], zmax=3.5)
    assert len(xyz) == 0


def test_quat_identity_and_yaw():
    assert np.allclose(quat_to_rot(0, 0, 0, 1), np.eye(3))
    s = np.sqrt(0.5)
    assert np.allclose(quat_to_rot(0, 0, s, s) @ [1, 0, 0], [0, 1, 0])


def test_frames_roundtrip():
    xyz = np.array([[1, 2, 3], [-4, 5, -6]], np.int16)
    rgb = np.array([[1, 2, 3], [250, 251, 252]], np.uint8)
    buf = encode_chunk(7, xyz, rgb) + encode_graph([3, 7], [[0, 0, 0, 0, 0, 0, 1], [1, 2, 0, 0, 0, 0, 1]])
    (k1, (i, x, c)), (k2, (ids, poses)) = list(parse(buf))
    assert k1 == T_CHUNK and i == 7 and (x == xyz).all() and (c == rgb).all()
    assert k2 == T_GRAPH and list(ids) == [3, 7] and np.allclose(poses[1, :2], [1, 2])


def pts(n=3):
    return np.ones((n, 3), np.int16), np.ones((n, 3), np.uint8)


def test_cloudmap_incremental_prune_and_reset():
    m = CloudMap()
    P = [0, 0, 0, 0, 0, 0, 1]
    m.update([1], [P], {1: pts()})
    s0, seq, frames = m.snapshot()
    assert len(frames) == 2
    m.update([2, 1], [P, P], {2: pts(), 9: pts()})    # 9 is not in the graph: dropped
    seq2, new = m.since(seq)
    assert len(new) == 2 and sorted(m.chunks) == [1, 2]
    assert m.since(seq2) == (seq2, [])
    m.update([1, 2], [P, P], {})                      # unchanged graph: nothing to send
    assert m.since(seq2) == (seq2, [])
    m.update([2], [P], {})                            # node 1 removed from the graph
    assert sorted(m.chunks) == [2]
    m.update([1], [P], {1: pts()})                    # ids went backwards: new session
    assert m.session == s0 + 1 and sorted(m.chunks) == [1]
    assert m.missing() == []
    m.update([1, 5], [P, P], {})
    assert m.missing() == [5]


def test_since_too_old_needs_snapshot():
    m = CloudMap(log_len=2)
    P = [0, 0, 0, 0, 0, 0, 1]
    for i in range(1, 5):
        m.update(list(range(1, i + 1)), [P] * i, {i: pts()})
    assert m.since(0) is None
