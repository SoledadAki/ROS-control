"""Pure numpy helpers for rgbd_prep (unit-tested without ROS)."""
import numpy as np


def scale_k(k, sx, sy):
    """Intrinsics of an image resized by (sx, sy)."""
    k = np.array(k, dtype=np.float64).reshape(3, 3).copy()
    k[0, 0] *= sx
    k[0, 2] = (k[0, 2] + 0.5) * sx - 0.5
    k[1, 1] *= sy
    k[1, 2] = (k[1, 2] + 0.5) * sy - 0.5
    return k


def register_depth(depth_m, kd, kc, r, t, shape, max_range=0.0, stride=1):
    """Depth image (metres, depth optical frame) -> depth image seen from the colour camera.

    r, t: colour optical <- depth optical. kc: colour intrinsics already scaled to `shape` (h, w).
    Nearest point wins where several land on one pixel; pixels nothing lands on are 0.
    stride: use every stride-th depth pixel (enough when the output is smaller than the input).
    """
    h, w = shape
    sub = depth_m[::stride, ::stride]
    v, u = np.nonzero(sub > 0.0)
    z = sub[v, u]
    v, u = v * stride, u * stride
    if max_range > 0.0:
        keep = z <= max_range
        v, u, z = v[keep], u[keep], z[keep]
    p = np.stack([(u - kd[0, 2]) * z / kd[0, 0], (v - kd[1, 2]) * z / kd[1, 1], z], axis=1)
    p = p @ r.T + t
    zc = p[:, 2]
    ok = zc > 0.05
    p, zc = p[ok], zc[ok]
    uc = np.rint(p[:, 0] * kc[0, 0] / zc + kc[0, 2]).astype(np.int64)
    vc = np.rint(p[:, 1] * kc[1, 1] / zc + kc[1, 2]).astype(np.int64)
    ok = (uc >= 0) & (uc < w) & (vc >= 0) & (vc < h)
    idx, zc = vc[ok] * w + uc[ok], zc[ok]
    out = np.zeros(h * w, np.float32)
    if idx.size:
        order = np.lexsort((zc, idx))                 # by pixel, nearest first
        idx, zc = idx[order], zc[order]
        first = np.r_[True, idx[1:] != idx[:-1]]
        out[idx[first]] = zc[first]
    return out.reshape(h, w)


def mask_people(depth_m, boxes, band=0.5, pct=20.0, pad=0.08, min_px=30):
    """Zero the depth of each person box (pixel coords of depth_m) in place.

    A person is the near part of the box: pixels closer than the box's `pct` percentile + band;
    the wall behind stays. Returns [(u_centre, distance)] for boxes that had depth.
    """
    h, w = depth_m.shape
    found = []
    for b in boxes:
        x1, y1, x2, y2 = b[:4]
        px, py = (x2 - x1) * pad, (y2 - y1) * pad
        x1, x2 = int(max(0, np.floor(x1 - px))), int(min(w, np.ceil(x2 + px)))
        y1, y2 = int(max(0, np.floor(y1 - py))), int(min(h, np.ceil(y2 + py)))
        if x2 <= x1 or y2 <= y1:
            continue
        roi = depth_m[y1:y2, x1:x2]
        valid = roi[roi > 0.0]
        if valid.size < min_px:
            continue
        near = float(np.percentile(valid, pct))
        roi[(roi > 0.0) & (roi < near + band)] = 0.0
        found.append((0.5 * (x1 + x2), near + 0.15))
    return found


def person_point(u, dist, k):
    """Optical-frame point of a person at image column u, `dist` metres along the optical axis."""
    return np.array([(u - k[0, 2]) * dist / k[0, 0], 0.0, dist])


def filter_scan(ranges, angle_min, angle_inc, people_xy, radius=0.45, self_range=0.15):
    """Copy of the scan with chassis hits and points near people (scan-frame xy) set to inf."""
    r = np.array(ranges, dtype=np.float32)
    r[r < self_range] = np.inf
    if len(people_xy):
        a = angle_min + angle_inc * np.arange(r.size)
        fin = np.isfinite(r)
        x, y = r * np.cos(a), r * np.sin(a)
        near = np.zeros(r.size, bool)
        for px, py in people_xy:
            near |= fin & ((x - px) ** 2 + (y - py) ** 2 < radius * radius)
        r[near] = np.inf
    return r
