"""Frontier search on an occupancy grid (pure functions, for c21_slam.explorer).

A frontier is free space next to unknown space. Frontier cells are grouped into clusters; each
cluster gets a goal: a free cell with enough clearance from obstacles near the cluster, which is
where the car drives to look into the unknown.
Grid convention (nav_msgs/OccupancyGrid): row 0 = origin y, -1 unknown, 0..100 occupancy.
"""
import math

import cv2
import numpy as np

FREE_MAX, OCC_MIN = 25, 65
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


class Grid:
    def __init__(self, data, width, height, res, ox, oy):
        d = np.asarray(data, np.int16).reshape(height, width)
        self.res, self.ox, self.oy = float(res), float(ox), float(oy)
        self.free = (d >= 0) & (d <= FREE_MAX)
        self.occ = d >= OCC_MIN
        self.unknown = d < 0

    @classmethod
    def from_msg(cls, m):
        i = m.info
        return cls(m.data, i.width, i.height, i.resolution, i.origin.position.x, i.origin.position.y)

    @property
    def shape(self):
        return self.free.shape

    def to_world(self, rc):
        rc = np.asarray(rc, np.float64).reshape(-1, 2)
        return np.stack([self.ox + (rc[:, 1] + 0.5) * self.res, self.oy + (rc[:, 0] + 0.5) * self.res], 1)

    def to_cell(self, x, y):
        return int(math.floor((y - self.oy) / self.res)), int(math.floor((x - self.ox) / self.res))

    def add_obstacles(self, xy):
        """Mark extra obstacles (x, y) in the grid frame, e.g. ones only the camera sees."""
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        r = np.floor((xy[:, 1] - self.oy) / self.res).astype(int)
        c = np.floor((xy[:, 0] - self.ox) / self.res).astype(int)
        h, w = self.shape
        k = (r >= 0) & (r < h) & (c >= 0) & (c < w)
        r, c = r[k], c[k]
        self.occ[r, c], self.free[r, c], self.unknown[r, c] = True, False, False

    def clearance(self):
        """Distance (m) of every cell to the nearest occupied cell."""
        if not self.occ.any():
            return np.full(self.shape, 1e3, np.float32)
        return cv2.distanceTransform((~self.occ).astype(np.uint8), cv2.DIST_L2, 5) * self.res


def frontier_mask(g, min_hole=25):
    """Free cells 4-adjacent to unknown. Small unknown pockets inside the map are not frontiers."""
    unk = g.unknown.astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(unk, connectivity=4)
    small = np.zeros(n, bool)
    small[1:] = stats[1:, cv2.CC_STAT_AREA] < min_hole
    unk[small[lab]] = 0
    return g.free & (cv2.dilate(unk, CROSS) > 0)


def clusters(mask, min_cells=8):
    """Frontier mask -> list of (N, 2) row/col arrays, one per 8-connected cluster of >= min_cells."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    out = []
    for k in range(1, n):
        rc = np.argwhere(lab == k)
        if len(rc) >= min_cells:
            out.append(rc)
    return out


def near_any(pt, pts, r):
    return any(math.hypot(pt[0] - p[0], pt[1] - p[1]) < r for p in pts)


def candidates(g, robot, home, radius=8.0, clearance=0.3, min_cells=8, blacklist=(), black_r=0.5,
               search_r=0.8):
    """Goals for every frontier cluster, cheapest first.

    robot/home: (x, y) in the grid frame. Goals farther than `radius` (> 0) from home and goals in the
    blacklist are dropped. Returns dicts: goal (x, y), target (x, y) cluster centre, size (m), cost."""
    cl = clusters(frontier_mask(g), min_cells)
    if not cl:
        return []
    dist = g.clearance()
    ok = g.free & (dist >= clearance)
    ok_rc = np.argwhere(ok)
    ok_xy = g.to_world(ok_rc) if len(ok_rc) else np.zeros((0, 2))
    out = []
    for rc in cl:
        xy = g.to_world(rc)
        c = xy.mean(0)
        target = xy[np.argmin(((xy - c) ** 2).sum(1))]          # a frontier cell, not the empty middle
        inside = ok[rc[:, 0], rc[:, 1]]
        if inside.any():
            pool = xy[inside]
        else:
            if not len(ok_xy):
                continue
            pool = ok_xy[((ok_xy - target) ** 2).sum(1) < search_r ** 2]
            if not len(pool):
                continue
        goal = pool[np.argmin(((pool - target) ** 2).sum(1))]
        goal = (float(goal[0]), float(goal[1]))
        if radius > 0 and math.hypot(goal[0] - home[0], goal[1] - home[1]) > radius:
            continue
        if near_any(goal, blacklist, black_r):
            continue
        size = len(rc) * g.res
        d = math.hypot(goal[0] - robot[0], goal[1] - robot[1])
        out.append({'goal': goal, 'target': (float(target[0]), float(target[1])), 'size': round(size, 2),
                    'cost': d - 0.5 * min(size, 3.0)})
    out.sort(key=lambda c: c['cost'])
    return out


def frontier_left(g, pt, r=0.4):
    """Is there still frontier within r of pt?"""
    m = frontier_mask(g)
    i, j = g.to_cell(*pt)
    k = int(math.ceil(r / g.res))
    h, w = m.shape
    sub = m[max(0, i - k):min(h, i + k + 1), max(0, j - k):min(w, j + k + 1)]
    return bool(sub.any())


def path_length(xy):
    xy = np.asarray(xy, np.float64).reshape(-1, 2)
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum()) if len(xy) > 1 else 0.0


def face(goal, target, robot):
    """Arrival heading: towards the frontier; from the robot when the goal is the target itself."""
    dx, dy = target[0] - goal[0], target[1] - goal[1]
    if math.hypot(dx, dy) < 0.05:
        dx, dy = goal[0] - robot[0], goal[1] - robot[1]
    return math.atan2(dy, dx)


class ObstacleMemory:
    """Obstacles the local costmap sees but the map lacks, in map cells of `res`: the camera's (a shoe
    rack under a bed, a chair base) that the lidar plane passes over, so the rtabmap grid keeps them
    free. A cell is forgotten once seen free `forget` times in a row (a costmap clear blanks it once).
    update() swaps in a new dict, so another thread can read cells / xy() without a lock."""

    def __init__(self, res=0.05, forget=3):
        self.res, self.forget = res, forget
        self.cells = {}                  # (i, j) -> free looks in a row

    def _keys(self, xy):
        xy = np.asarray(xy, np.float64).reshape(-1, 2)
        return set(map(tuple, np.floor(xy / self.res).astype(int).tolist()))

    def update(self, occ_xy, free_xy):
        cells = dict(self.cells)
        for k in self._keys(free_xy) & cells.keys():
            cells[k] += 1
            if cells[k] >= self.forget:
                del cells[k]
        for k in self._keys(occ_xy):
            cells[k] = 0
        self.cells = cells

    def xy(self):
        cells = self.cells
        if not cells:
            return np.zeros((0, 2))
        return (np.array(list(cells), np.float64) + 0.5) * self.res


def path_blocked(path, obstacles, robot, r=0.17, skip=0.3):
    """Does the path (robot centre) pass within r of an obstacle? Ignores the first `skip` m around the
    robot: what is right next to it now is the controller's business, not a reason to drop a goal."""
    path = np.asarray(path, np.float64).reshape(-1, 2)
    obs = np.asarray(obstacles, np.float64).reshape(-1, 2)
    if not len(path) or not len(obs):
        return False
    path = path[np.hypot(path[:, 0] - robot[0], path[:, 1] - robot[1]) > skip]
    if not len(path):
        return False
    lo, hi = path.min(0) - r, path.max(0) + r
    obs = obs[((obs >= lo) & (obs <= hi)).all(1)]
    if not len(obs):
        return False
    d2 = ((path[:, None, :] - obs[None, :, :]) ** 2).sum(2)
    return bool((d2 < r * r).any())


class Trail:
    """Breadcrumbs of the robot's own recent path (map frame): the way back out when it gets boxed in."""

    def __init__(self, step=0.1, keep=4.0):
        self.step, self.keep = step, keep
        self.pts = []

    def add(self, x, y):
        if self.pts and math.hypot(x - self.pts[-1][0], y - self.pts[-1][1]) < self.step:
            return
        self.pts.append((float(x), float(y)))
        while len(self.pts) > 2 and path_length(self.pts[1:]) > self.keep:
            self.pts.pop(0)

    def back(self, robot, dist):
        """Breadcrumbs to retrace, newest first, until `dist` m from the robot along the trail.

        Returns (points, skip): skip = newest breadcrumbs right under the robot (left out)."""
        out, d, last, skip = [], 0.0, robot, 0
        for p in reversed(self.pts):
            seg = math.hypot(p[0] - last[0], p[1] - last[1])
            if not out and seg < self.step:
                skip += 1
                continue
            out.append(p)
            d += seg
            last = p
            if d >= dist:
                break
        return out, skip

    def drop(self, n):
        """Forget the n newest breadcrumbs (retraced)."""
        if n > 0:
            del self.pts[-n:]


def base_vel(robot, target, speed):
    """Holonomic (vx, vy) in the base frame driving straight at the map-frame target, no turning."""
    dx, dy = target[0] - robot[0], target[1] - robot[1]
    d = math.hypot(dx, dy)
    if d < 1e-6:
        return 0.0, 0.0
    v = min(speed, d) / d
    c, s = math.cos(robot[2]), math.sin(robot[2])
    return v * (c * dx + s * dy), v * (-s * dx + c * dy)


def escape_spots(g, robot, body=0.13, open_clear=0.3, dists=(0.25, 0.4, 0.6), n_dir=12, near=0.2):
    """Open spots a short straight move away, best first: for when the planner sees the robot's own
    cell boxed in (inflation / unseen cells right around it) though it is not really stuck.

    robot: (x, y, yaw). A move must stay on known, non-occupied cells with `body` clearance (the
    first `near` m may be unseen: right around the robot the sensors see nothing); the spot needs
    `open_clear`. Ahead first (the lidar sees ahead; the rear is blind), then short."""
    dist = g.clearance()
    h, w = g.shape
    x0, y0, yaw = robot

    def cell_ok(x, y, clear, allow_unknown):
        i, j = g.to_cell(x, y)
        if not (0 <= i < h and 0 <= j < w):
            return False
        if g.occ[i, j] or dist[i, j] < clear:
            return False
        return allow_unknown or g.free[i, j]

    out = []
    for k in range(n_dir):
        rel = 2 * math.pi * k / n_dir
        if rel > math.pi:
            rel -= 2 * math.pi
        a = yaw + rel
        ca, sa = math.cos(a), math.sin(a)
        for d in dists:
            steps = int(d / (g.res * 0.5)) + 1
            if all(cell_ok(x0 + ca * s, y0 + sa * s, body, s < near)
                   for s in np.linspace(0.0, d, steps)[1:]) and \
                    cell_ok(x0 + ca * d, y0 + sa * d, open_clear, False):
                out.append({'xy': (x0 + ca * d, y0 + sa * d), 'cost': d + 0.4 * abs(rel)})
                break                                  # shortest open spot this way
    out.sort(key=lambda s: s['cost'])
    return [s['xy'] for s in out]
