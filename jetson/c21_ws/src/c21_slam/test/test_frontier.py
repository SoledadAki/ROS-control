import math

import numpy as np

from c21_slam import frontier as F

RES = 0.05


def room(w=120, h=80):
    """Known free room 3 m x 2 m (walls around) inside unknown, with a 1 m door in the right wall
    opening onto unknown space."""
    d = np.full((h, w), -1, np.int8)
    d[10:51, 10:71] = 100
    d[11:50, 11:70] = 0
    d[25:45, 70] = 0                                  # door: free cells next to unknown
    return d


def grid(d):
    return F.Grid(d.ravel(), d.shape[1], d.shape[0], RES, -1.0, -2.0)


def test_cells_roundtrip():
    g = grid(room())
    r, c = 30, 40
    x, y = g.to_world((r, c))[0]
    assert g.to_cell(x, y) == (r, c)
    assert math.isclose(x, -1.0 + 40.5 * RES) and math.isclose(y, -2.0 + 30.5 * RES)


def test_door_is_the_only_frontier():
    g = grid(room())
    m = F.frontier_mask(g)
    rc = np.argwhere(m)
    assert len(rc) == 20 and set(rc[:, 1]) == {70}
    assert len(F.clusters(m)) == 1


def test_small_unknown_pocket_ignored():
    d = room()
    d[20:23, 30:33] = -1                              # 9 unseen cells inside the room
    assert np.argwhere(F.frontier_mask(grid(d)))[:, 1].tolist() == [70] * 20


def test_candidate_goal_has_clearance():
    g = grid(room())
    home = tuple(g.to_world((30, 20))[0])
    c = F.candidates(g, home, home, radius=8.0, clearance=0.3)
    assert len(c) == 1
    gx, gy = c[0]['goal']
    i, j = g.to_cell(gx, gy)
    assert g.free[i, j] and g.clearance()[i, j] >= 0.3
    assert math.hypot(gx - c[0]['target'][0], gy - c[0]['target'][1]) < 0.8
    assert c[0]['size'] == round(20 * RES, 2)


def test_radius_and_blacklist():
    g = grid(room())
    home = tuple(g.to_world((30, 20))[0])
    assert F.candidates(g, home, home, radius=1.0) == []
    assert F.candidates(g, home, home, radius=0)          # 0 = no limit
    goal = F.candidates(g, home, home)[0]['goal']
    assert F.candidates(g, home, home, blacklist=[goal]) == []


def test_frontier_left_and_helpers():
    d = room()
    g = grid(d)
    door = tuple(g.to_world((35, 70))[0])
    assert F.frontier_left(g, door)
    d[25:45, 71:80] = 0                               # looked through the door: now known
    d[24, 70:81] = d[45, 70:81] = d[25:45, 80] = 100
    assert not F.frontier_left(grid(d), door)
    assert F.path_length([(0, 0), (3, 4), (3, 5)]) == 6.0
    assert F.face((0, 0), (1, 0), (-5, -5)) == 0.0
    assert math.isclose(F.face((1, 1), (1, 1), (0, 0)), math.pi / 4)


def test_trail_back_and_drop():
    t = F.Trail(step=0.1, keep=4.0)
    for i in range(41):                      # drove 6 m along +x
        t.add(i * 0.15, 0.0)
    assert 4.0 <= F.path_length(t.pts) <= 4.15 + 1e-9
    t.add(6.05, 0.0)                         # too close: ignored
    assert t.pts[-1] == (6.0, 0.0)
    pts, skip = t.back((6.0, 0.0), 1.0)
    assert skip == 1 and abs(pts[0][0] - 5.85) < 1e-6 and abs(pts[-1][0] - 4.95) < 1e-6
    t.drop(skip + len(pts))
    assert abs(t.pts[-1][0] - 4.8) < 1e-6
    assert t.back((4.8, 0.0), 10.0)[0][-1] == t.pts[0]


def test_base_vel_holonomic():
    import math
    vx, vy = F.base_vel((0, 0, 0.0), (-1, 0), 0.06)        # straight back
    assert abs(vx + 0.06) < 1e-9 and abs(vy) < 1e-9
    vx, vy = F.base_vel((0, 0, math.pi / 2), (-1, 0), 0.06)  # facing +y, target -x: to the left
    assert abs(vx) < 1e-9 and abs(vy - 0.06) < 1e-9
    vx, vy = F.base_vel((0, 0, 0.0), (0.01, 0), 0.06)       # never overshoots
    assert abs(vx - 0.01) < 1e-9


def test_escape_spots():
    import math
    d = np.zeros((60, 60), np.int16)            # 3 x 3 m free, 5 cm
    d[:, 26] = 100                              # wall 0.2 m behind the robot (x = 1.3)
    d[40:, 30:40] = 100                         # block ahead-left (y >= 2.0)
    g = F.Grid(d.ravel(), 60, 60, 0.05, 0.0, 0.0)
    spots = F.escape_spots(g, (1.5, 1.5, 0.0))
    assert spots
    x, y = spots[0]
    assert x > 1.5 + 0.2 and abs(y - 1.5) < 0.05        # straight ahead is open: take it
    assert all(sx > 1.3 for sx, _ in spots)              # never through the wall
    spots = F.escape_spots(g, (1.5, 1.5, math.pi))      # facing the wall: still finds the open side
    assert spots and spots[0][0] > 1.5


def test_obstacle_memory_and_path_blocked():
    m = F.ObstacleMemory(res=0.05, forget=3)
    m.update([(1.02, 0.01)], [])
    assert len(m.xy()) == 1
    for _ in range(2):
        m.update([], [(1.01, 0.02)])
    assert len(m.xy()) == 1                     # one costmap clear doesn't wipe it
    m.update([(1.02, 0.01)], [(1.02, 0.01)])    # marked again: count reset
    m.update([], [(1.02, 0.01)])
    m.update([], [(1.02, 0.01)])
    assert len(m.xy()) == 1
    m.update([], [(1.02, 0.01)])
    assert len(m.xy()) == 0

    path = [(x / 10, 0.0) for x in range(21)]
    assert F.path_blocked(path, [(1.0, 0.1)], (0.0, 0.0))
    assert not F.path_blocked(path, [(1.0, 0.3)], (0.0, 0.0))
    assert not F.path_blocked(path, [(0.1, 0.05)], (0.0, 0.0))   # right next to the robot: ignored
    assert not F.path_blocked(path, [], (0.0, 0.0))

    g = F.Grid(np.zeros(100, np.int8), 10, 10, 0.1, 0.0, 0.0)
    g.add_obstacles([(0.55, 0.35), (5.0, 5.0)])
    assert g.occ[3, 5] and not g.free[3, 5] and g.occ.sum() == 1
