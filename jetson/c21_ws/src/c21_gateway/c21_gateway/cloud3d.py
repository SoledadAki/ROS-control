"""Coloured 3D cloud of an RTAB-Map session for the APP.

Every RTAB-Map node (key frame) becomes one small coloured chunk in the robot base frame; the APP
places each chunk with the node's optimized pose, so a loop closure only re-sends the graph.

Stream / file format: a sequence of frames  [u8 type][u32 len][payload], little endian.
   0 RESET   (empty)                      drop everything (new mapping session)
   1 CHUNK   i32 id, u32 n, n x 3 i16 xyz (mm, base frame), n x 3 u8 rgb
   2 GRAPH   u32 n, n x i32 id, n x 7 f32 pose (x y z qx qy qz qw, map frame); ids in time order = path
"""
import os
import struct
import threading
from collections import deque

import cv2
import numpy as np

T_RESET, T_CHUNK, T_GRAPH = 0, 1, 2


def frame(kind, payload=b''):
    return struct.pack('<BI', kind, len(payload)) + payload


def encode_chunk(node_id, xyz_mm, rgb):
    n = len(xyz_mm)
    return frame(T_CHUNK, struct.pack('<iI', node_id, n)
                 + np.ascontiguousarray(xyz_mm, '<i2').tobytes() + np.ascontiguousarray(rgb, np.uint8).tobytes())


def encode_graph(ids, poses):
    ids = np.asarray(ids, '<i4')
    return frame(T_GRAPH, struct.pack('<I', len(ids)) + ids.tobytes()
                 + np.asarray(poses, '<f4').reshape(-1, 7).tobytes())


def parse(buf):
    """Inverse of the encoders (tests / tooling): yields (type, value)."""
    o = 0
    while o + 5 <= len(buf):
        kind, n = struct.unpack_from('<BI', buf, o)
        p = buf[o + 5:o + 5 + n]
        o += 5 + n
        if kind == T_CHUNK:
            node_id, k = struct.unpack_from('<iI', p)
            xyz = np.frombuffer(p, '<i2', k * 3, 8).reshape(-1, 3)
            rgb = np.frombuffer(p, np.uint8, k * 3, 8 + k * 6).reshape(-1, 3)
            yield kind, (node_id, xyz, rgb)
        elif kind == T_GRAPH:
            k, = struct.unpack_from('<I', p)
            yield kind, (np.frombuffer(p, '<i4', k, 4), np.frombuffer(p, '<f4', k * 7, 4 + 4 * k).reshape(-1, 7))
        else:
            yield kind, None


def quat_to_rot(qx, qy, qz, qw):
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def node_points(bgr, depth, K, R, t, step=4, zmin=0.2, zmax=3.5, voxel=0.03):
    """Back-project a depth image (uint16 mm or float m) with its colour image into the base frame.

    K: 3x3 intrinsics of depth; R, t: camera optical frame -> base. Returns (int16 mm Nx3, uint8 rgb Nx3),
    one point per voxel."""
    h, w = depth.shape[:2]
    if bgr.shape[:2] != (h, w):
        bgr = cv2.resize(bgr, (w, h), interpolation=cv2.INTER_AREA)
    vs, us = np.mgrid[step // 2:h:step, step // 2:w:step]
    z = depth[vs, us].astype(np.float32)
    if depth.dtype == np.uint16:
        z *= 0.001
    ok = np.isfinite(z) & (z > zmin) & (z < zmax)
    u, v, z = us[ok], vs[ok], z[ok]
    fx, fy, cx, cy = K[0][0], K[1][1], K[0][2], K[1][2]
    cam = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1)
    p = cam @ np.asarray(R, np.float32).T + np.asarray(t, np.float32)
    col = bgr[v, u][:, ::-1]
    if len(p):
        _, keep = np.unique(np.floor(p / voxel).astype(np.int32), axis=0, return_index=True)
        p, col = p[keep], col[keep]
    return np.round(p * 1000).astype(np.int16), np.ascontiguousarray(col, np.uint8)


def decode_node(node, **kw):
    """rtabmap_msgs/Node with image data -> (xyz_mm, rgb) or None (no data / not decodable, e.g. RVL depth)."""
    d = node.data
    if not d.left_compressed or not d.right_compressed or not d.left_camera_info or not d.local_transform:
        return None
    bgr = cv2.imdecode(np.frombuffer(bytes(d.left_compressed), np.uint8), cv2.IMREAD_COLOR)
    depth = cv2.imdecode(np.frombuffer(bytes(d.right_compressed), np.uint8), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None or depth.ndim != 2:
        return None
    lt = d.local_transform[0]
    q, tr = lt.rotation, lt.translation
    K = np.asarray(d.left_camera_info[0].k, np.float64).reshape(3, 3)
    return node_points(bgr, depth, K, quat_to_rot(q.x, q.y, q.z, q.w), [tr.x, tr.y, tr.z], **kw)


class CloudMap:
    """Chunks + graph of the current session, with a sequence log for incremental streaming.

    Written from the ROS thread, read from the asyncio thread."""

    def __init__(self, log_len=3000):
        self.lock = threading.Lock()
        self.session = 0
        self.seq = 0
        self.log = deque(maxlen=log_len)     # (seq, frame)
        self.chunks = {}                     # id -> frame
        self.ids = []
        self.graph = None                    # frame

    def has(self, node_id):
        return node_id in self.chunks

    def missing(self):
        with self.lock:
            return [i for i in self.ids if i not in self.chunks]

    def _push(self, f):
        self.seq += 1
        self.log.append((self.seq, f))

    def reset(self):
        with self.lock:
            self.session += 1
            self.chunks, self.ids, self.graph = {}, [], None
            self.log.clear()

    def update(self, ids, poses, new_chunks):
        """ids/poses: the full optimized graph; new_chunks: {id: (xyz_mm, rgb)} decoded this round."""
        order = np.argsort(ids, kind='stable')
        ids = [int(ids[i]) for i in order]
        poses = [poses[i] for i in order]
        if self.ids and ids and ids[-1] < self.ids[-1]:
            self.reset()                     # rtabmap restarted with a fresh database
        with self.lock:
            keep = set(ids)
            for i in [i for i in self.chunks if i not in keep]:
                del self.chunks[i]
            g = encode_graph(ids, poses) if ids else None
            if g is not None and g != self.graph:
                self.graph, self.ids = g, ids
                self._push(g)
            for i, (xyz, rgb) in new_chunks.items():
                if i in keep and len(xyz):
                    self.chunks[i] = f = encode_chunk(i, xyz, rgb)
                    self._push(f)

    def snapshot(self):
        with self.lock:
            frames = ([self.graph] if self.graph else []) + list(self.chunks.values())
            return self.session, self.seq, frames

    def since(self, seq):
        """Frames after seq, or None when the log no longer reaches back that far."""
        with self.lock:
            if seq == self.seq:
                return seq, []
            if not self.log or self.log[0][0] > seq + 1:
                return None
            return self.seq, [f for s, f in self.log if s > seq]

    def save(self, path):
        _, _, frames = self.snapshot()
        if not frames:
            return False
        with open(path + '.tmp', 'wb') as f:
            for fr in frames:
                f.write(fr)
        os.replace(path + '.tmp', path)
        return True
