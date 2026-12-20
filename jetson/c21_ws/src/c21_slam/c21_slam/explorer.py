"""Autonomous exploration for rtab_explore: drive to frontiers of the RTAB-Map grid with Nav2.

    in : map (rtabmap grid), TF map -> base_footprint, battery, c21/estop,
         c21/behavior_hold (gateway: APP link down), c21/explore_cmd (String: stop|pause|resume|home|start)
    out: navigate_to_pose / compute_path_to_pose goals (Nav2 -> cmd_vel_nav, under the arbiter),
         cmd_vel_nav (rescue only), c21/beep, c21/explore_state (JSON, 2 Hz)

Starts by itself once Nav2, the map and TF are up: 3 beeps, 3 s, then goes. Safety: forward only,
slow (Nav2 config); an APP link loss pauses it and it goes on if the link is back within
resume_s, else it stops where it is; e-stop or the joystick stop it. It only explores within
`radius` m of where it started and for `minutes` (0 = no limit); at the end, with no frontier left or with a low
battery it drives back to the start and asks the gateway to save the map (save_req counter).
Boxed in (no frontier and not the start reachable from where it stands), it first moves straight to
an open spot a short way off (ahead preferred: the rear is lidar-blind) from which a path can be
planned; failing that it backs out along its own breadcrumbs, 1 / 2 / 3 m, without turning (the
arbiter caps blind directions, the path was free). Then it plans again.
"""
import json
import math
import threading
import time

import numpy as np
import rclpy
import rclpy.executors
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import BatteryState
from std_msgs.msg import Bool, String, UInt8
from tf2_ros import Buffer, TransformListener

from c21_slam import frontier as F

ACTIVE = ('exploring', 'returning')


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Explorer(Node):
    def __init__(self):
        super().__init__('c21_explorer')
        dp = self.declare_parameter
        self.radius = float(dp('radius', 0.0).value)
        self.minutes = float(dp('minutes', 0.0).value)
        self.battery_min = float(dp('battery_min', 25.0).value)       # %
        self.clearance = dp('clearance', 0.3).value
        self.min_cells = dp('min_frontier_cells', 8).value
        self.black_r = dp('blacklist_radius', 0.5).value
        self.n_check = dp('candidates_checked', 5).value
        self.resume_s = dp('resume_s', 15.0).value
        self.goal_s = dp('goal_timeout_s', 60.0).value
        self.stall_s = dp('stall_s', 10.0).value                    # no move / turn this long: give up the goal
        self.empty_rounds = dp('empty_rounds', 4).value
        self.rescue_speed = dp('rescue_speed', 0.12).value          # m/s (the arbiter caps blind directions)
        self.rescue_max = dp('rescue_tries', 3).value

        cb = ReentrantCallbackGroup()
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.grid = None
        self.create_subscription(OccupancyGrid, 'map', self._on_map, latched, callback_group=cb)
        self.costmap = None              # only to log what boxed the robot in
        self.create_subscription(OccupancyGrid, 'global_costmap/costmap', self._on_costmap, 1, callback_group=cb)
        self.seen = F.ObstacleMemory()   # what only the camera sees; frontiers behind it are skipped
        self.create_subscription(OccupancyGrid, 'local_costmap/costmap', self._on_local, 1, callback_group=cb)
        self.create_subscription(BatteryState, 'battery', self._on_battery, 5, callback_group=cb)
        self.create_subscription(Bool, 'c21/estop', self._on_estop, 10, callback_group=cb)
        self.create_subscription(Bool, 'c21/behavior_hold', self._on_hold, 10, callback_group=cb)
        self.create_subscription(String, 'c21/explore_cmd', self._on_cmd, 10, callback_group=cb)
        self.beep_pub = self.create_publisher(UInt8, 'c21/beep', 10)
        self.state_pub = self.create_publisher(String, 'c21/explore_state', 5)
        self.vel_pub = self.create_publisher(Twist, 'cmd_vel_nav', 10)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose', callback_group=cb)
        self.plan = ActionClient(self, ComputePathToPose, 'compute_path_to_pose', callback_group=cb)
        self.tf = Buffer()
        TransformListener(self.tf, self)

        self.lock = threading.Lock()
        self.status, self.msg = 'starting', '等待导航启动'
        self.cmds = []
        self.home = None                 # (x, y, yaw) in map
        self.goal = None                 # {'kind', 'x', 'y', 'yaw', 'target', 'since', 'handle', 'result'}
        self.black = []
        self.visited = 0
        self.n_frontiers = 0
        self.active_s, self._active_t = 0.0, None
        self.paused_from = None          # status to go back to on resume
        self.user_paused = False
        self.hold_since = None           # paused by the APP link
        self.low_batt_since = None
        self.battery = None
        self.save_req = 0
        self.home_tries = 0
        self._empty = 0
        self.trail = F.Trail()
        self.rescues = 0
        self.plan_why = ''
        self.path = []                   # last planned path (x, y)
        self.create_timer(0.5, self._publish, callback_group=cb)
        threading.Thread(target=self._run, daemon=True).start()

    # ---- inputs ----
    def _on_map(self, msg):
        self.grid = msg

    def _on_costmap(self, msg):
        self.costmap = msg

    def _on_local(self, msg):
        """Remember lethal local-costmap cells the map has free; forget them once the camera sees floor
        there (free cells straight ahead, 0.3..1.5 m)."""
        g, p = self.grid, self.pose()
        if g is None or p is None:
            return
        try:
            t = self.tf.lookup_transform('map', msg.header.frame_id, Time())
        except Exception:  # noqa: BLE001
            return
        i = msg.info
        d = np.asarray(msg.data, np.int16).reshape(i.height, i.width)
        rr, cc = np.nonzero((d == 100) | (d == 0))
        if not len(rr):
            return
        a = yaw_of(t.transform.rotation)
        lx = i.origin.position.x + (cc + 0.5) * i.resolution
        ly = i.origin.position.y + (rr + 0.5) * i.resolution
        x = t.transform.translation.x + math.cos(a) * lx - math.sin(a) * ly
        y = t.transform.translation.y + math.sin(a) * lx + math.cos(a) * ly
        dist = np.hypot(x - p[0], y - p[1])
        occ = d[rr, cc] == 100
        gm = g.info
        gr = np.floor((y - gm.origin.position.y) / gm.resolution).astype(int)
        gc = np.floor((x - gm.origin.position.x) / gm.resolution).astype(int)
        on_map = np.zeros(len(x), bool)       # a map wall within 2 cells: the same wall, a bit off
        gd = np.asarray(g.data, np.int8).reshape(gm.height, gm.width) >= F.OCC_MIN
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                r, c = gr + dr, gc + dc
                k = (r >= 0) & (r < gm.height) & (c >= 0) & (c < gm.width)
                on_map[k] |= gd[r[k], c[k]]
        new = occ & ~on_map & (dist > 0.25)
        ahead = np.abs(np.remainder(np.arctan2(y - p[1], x - p[0]) - p[2] + math.pi, math.tau) - math.pi) < 0.6
        clear = ~occ & ahead & (dist > 0.3) & (dist < 1.5)
        self.seen.update(np.stack([x[new], y[new]], 1), np.stack([x[clear], y[clear]], 1))

    def _on_battery(self, msg):
        if math.isfinite(msg.percentage) and msg.percentage > 0:
            self.battery = msg.percentage * 100

    def _on_estop(self, msg):
        if msg.data:
            self._push('estop')

    def _on_hold(self, msg):
        self._push('hold' if msg.data else 'release')

    def _on_cmd(self, msg):
        self._push(msg.data.strip())

    def _push(self, c):
        with self.lock:
            self.cmds.append(c)

    # ---- helpers ----
    def pose(self):
        try:
            t = self.tf.lookup_transform('map', 'base_footprint', Time())
        except Exception:  # noqa: BLE001
            return None
        return t.transform.translation.x, t.transform.translation.y, yaw_of(t.transform.rotation)

    def _set(self, status, msg=''):
        if status != self.status or msg != self.msg:
            self.get_logger().info(f'{status}: {msg}')
        now = time.monotonic()
        if self._active_t is not None:
            self.active_s += now - self._active_t
        self._active_t = now if status in ACTIVE else None
        self.status, self.msg = status, msg

    def elapsed(self):
        return self.active_s + (time.monotonic() - self._active_t if self._active_t else 0.0)

    @staticmethod
    def _wait(fut, timeout):
        t0 = time.monotonic()
        while not fut.done():
            if time.monotonic() - t0 > timeout:
                return None
            time.sleep(0.02)
        return fut.result()

    def _pose_msg(self, x, y, yaw):
        from geometry_msgs.msg import PoseStamped
        p = PoseStamped()
        p.header.frame_id = 'map'
        p.header.stamp = self.get_clock().now().to_msg()
        p.pose.position.x, p.pose.position.y = float(x), float(y)
        p.pose.orientation.z, p.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return p

    def plan_length(self, x, y, yaw, start=None):
        """Path length to (x, y) from the robot, or from `start` (x, y); None if there is no real path."""
        g = ComputePathToPose.Goal()
        g.goal = self._pose_msg(x, y, yaw)
        g.use_start = start is not None
        if start is not None:
            g.start = self._pose_msg(start[0], start[1], 0.0)
        self.plan_why = 'no planner'
        h = self._wait(self.plan.send_goal_async(g), 3.0)
        if h is None or not h.accepted:
            return None
        self.plan_why = 'planner timeout'
        r = self._wait(h.get_result_async(), 5.0)
        if r is None or r.status != 4 or not r.result.path.poses:      # 4 = SUCCEEDED
            self.plan_why = 'planner failed' if r is not None else self.plan_why
            return None
        ps = r.result.path.poses
        end, first = ps[-1].pose.position, ps[0].pose.position
        p = self.pose() if start is None else start
        if math.hypot(end.x - x, end.y - y) > 0.35:
            self.plan_why = f'ends {math.hypot(end.x - x, end.y - y):.2f} m short'
            return None
        # navfn with a tolerance returns a stub near the goal when the start is cut off from it
        if p is not None and math.hypot(first.x - p[0], first.y - p[1]) > 0.5:
            self.plan_why = f'starts {math.hypot(first.x - p[0], first.y - p[1]):.2f} m away'
            return None
        self.plan_why = ''
        self.path = [(q.pose.position.x, q.pose.position.y) for q in ps]
        return F.path_length(self.path)

    def send(self, kind, x, y, yaw, target=None, length=0.0):
        h = self._wait(self.nav.send_goal_async(NavigateToPose.Goal(pose=self._pose_msg(x, y, yaw))), 3.0)
        if h is None or not h.accepted:
            return False
        g = {'kind': kind, 'x': x, 'y': y, 'yaw': yaw, 'target': target, 'since': time.monotonic(),
             'handle': h, 'result': None, 'timeout': self.goal_s + length / 0.1,
             'ref': self.pose(), 'moved': time.monotonic()}

        def done(fut, g=g):
            try:
                g['result'] = fut.result().status
            except Exception:  # noqa: BLE001
                g['result'] = 6
        h.get_result_async().add_done_callback(done)
        self.goal = g
        return True

    def cancel(self):
        g, self.goal = self.goal, None
        if g is not None and g['result'] is None:
            self._wait(g['handle'].cancel_goal_async(), 2.0)

    # ---- main loop ----
    def _run(self):
        while rclpy.ok() and (self.pose() is None or self.grid is None or
                              not self.nav.server_is_ready() or not self.plan.server_is_ready()):
            self._drain()
            time.sleep(0.5)
        self.home = self.pose()
        t0 = None
        while rclpy.ok() and self.status == 'starting':      # 3 beeps, 3 s, go (not while held)
            self._drain()
            if self.hold_since is not None:
                t0 = None
            elif t0 is None:
                t0 = time.monotonic()
                self.beep_pub.publish(UInt8(data=3))
                self.msg = '3 秒后出发'
            elif time.monotonic() - t0 > 3.0:
                self._set('exploring', '')
            time.sleep(0.1)
        while rclpy.ok():
            try:
                self._drain()
                self._step()
            except Exception as e:  # noqa: BLE001 - keep the node alive, stop driving
                self.get_logger().error(f'explore step: {e}')
                self.cancel()
                self._set('failed', f'内部错误：{e}')
            time.sleep(0.3)

    def _drain(self):
        with self.lock:
            cmds, self.cmds = self.cmds, []
        for c in cmds:
            self._command(c)
        if self.hold_since is not None and time.monotonic() - self.hold_since > self.resume_s and \
                self.status in ('paused', 'starting'):
            self.hold_since = self.paused_from = None
            self.user_paused = False
            self._set('stopped', '网络中断')

    def _pause(self, msg):
        if self.status in ACTIVE:
            self.cancel()
            self.paused_from = self.status
            self._set('paused', msg)

    def _unpause(self):
        if self.status == 'paused' and self.hold_since is None and not self.user_paused:
            self._set(self.paused_from or 'exploring', '')
            self.paused_from = None

    def _command(self, c):
        s = self.status
        if c in ('estop', 'stop'):
            if s in ACTIVE + ('paused', 'starting'):
                self.cancel()
                self.hold_since = self.paused_from = None
                self.user_paused = False
                self._set('stopped', '急停' if c == 'estop' else '已停止')
        elif c == 'hold':                          # repeated while the APP link is down
            if self.hold_since is None and s in ACTIVE + ('paused', 'starting'):
                self.hold_since = time.monotonic()
                self._pause('网络断开，等待恢复')
        elif c == 'release':
            if self.hold_since is not None:
                self.hold_since = None
                self._unpause()
        elif c == 'pause':
            if s in ACTIVE:
                self.user_paused = True
                self._pause('已暂停')
        elif c == 'resume':
            self.user_paused = False
            self._unpause()
        elif c == 'home':
            if s in ('exploring', 'paused', 'stopped', 'done', 'failed') and self.home is not None:
                self.cancel()
                self.hold_since = self.paused_from = None
                self.user_paused = False
                self.home_tries = 0
                self._set('returning', '回起点')
        elif c == 'start':
            if s in ('stopped', 'done', 'failed') and self.home is not None:
                self.black, self.active_s = [], 0.0
                self._set('exploring', '')

    def _step(self):
        if self.status not in ACTIVE:
            return
        p = self.pose()
        if p is not None:
            self.trail.add(p[0], p[1])
        if self.status == 'exploring':
            why = self._limit()
            if why:
                self.cancel()
                self.home_tries = 0
                self._set('returning', why)
                return
        g = self.goal
        if g is not None:
            self._follow(g)
            return
        if self.status == 'returning':
            self._go_home()
        else:
            self._next_frontier()

    def _limit(self):
        if self.minutes > 0 and self.elapsed() > self.minutes * 60:
            return f'到时间（{self.minutes:g} 分钟）'
        if self.battery is not None and self.battery < self.battery_min:
            self.low_batt_since = self.low_batt_since or time.monotonic()
            if time.monotonic() - self.low_batt_since > 10:
                return f'电量低（{self.battery:.0f}%）'
        else:
            self.low_batt_since = None
        return None

    def _follow(self, g):
        if g['result'] is not None:
            ok = g['result'] == 4
            self.goal = None
            if g['kind'] == 'home':
                if ok:
                    self.save_req += 1
                    self._set('done', self.msg or '探索完成')
                return                     # not ok: _go_home retries
            self.black.append((g['x'], g['y']))
            if ok:
                self.visited += 1
                self.rescues = 0
            return
        now = time.monotonic()
        age = now - g['since']
        p = self.pose()
        if p is not None:
            r = g['ref']
            if r is None or math.hypot(p[0] - r[0], p[1] - r[1]) > 0.1 or \
                    abs(math.remainder(p[2] - r[2], math.tau)) > 0.3:
                g['ref'], g['moved'] = p, now
            elif now - g['moved'] > self.stall_s:
                # the local costmap sees what the global map doesn't (e.g. a chair base the lidar plane
                # passes over): the controller refuses, the planner keeps the same path. Give it up.
                self.cancel()
                ahead = (p[0] + 0.4 * math.cos(p[2]), p[1] + 0.4 * math.sin(p[2]))
                if g['kind'] == 'frontier':
                    self.black += [(g['x'], g['y']), ahead]
                self.get_logger().warn(f'{g["kind"]} goal stalled {self.stall_s:.0f} s at '
                                       f'({p[0]:.2f}, {p[1]:.2f}), giving it up')
                self._rescue(1)            # step out to open floor so the next plan starts elsewhere
                return
        if g['kind'] == 'frontier':
            grid = F.Grid.from_msg(self.grid)
            if g['target'] and not F.frontier_left(grid, g['target']):
                self.cancel()              # seen from the way: no need to drive all the way
                self.visited += 1
                return
            if age > g['timeout']:
                self.cancel()
                self.black.append((g['x'], g['y']))
                self.get_logger().warn('frontier goal timed out')
        elif age > g['timeout'] * 2:
            self.cancel()

    def _go_home(self):
        if self.home_tries >= 3:
            self.save_req += 1
            self._set('failed', '回不到起点')
            return
        self.home_tries += 1
        x, y, yaw = self.home
        n = self.plan_length(x, y, yaw)
        if n is None:
            if not self._rescue(self.home_tries):
                time.sleep(2.0)
            return
        if not self.send('home', x, y, yaw, length=n):
            time.sleep(1.0)

    def _next_frontier(self):
        p = self.pose()
        if p is None or self.grid is None:
            return
        grid = F.Grid.from_msg(self.grid)
        seen = self.seen.xy()
        grid.add_obstacles(seen)            # no frontier on / goal next to what the camera sees
        cand = F.candidates(grid, p[:2], self.home[:2], self.radius, self.clearance, self.min_cells,
                            self.black, self.black_r)
        self.n_frontiers = len(cand)
        best, mark = None, len(self.black)
        for c in cand[:self.n_check]:
            yaw = F.face(c['goal'], c['target'], p)
            n = self.plan_length(c['goal'][0], c['goal'][1], yaw)
            if n is not None and F.path_blocked(self.path, seen, p):
                # the planner only knows the map: its way goes through e.g. a shoe rack under a bed
                self.get_logger().info(f'frontier ({c["goal"][0]:.2f}, {c["goal"][1]:.2f}) skipped: '
                                       'path crosses an obstacle only the camera sees')
                n = None
            if n is None:
                self.black.append(c['goal'])
                continue
            cost = n - 0.5 * min(c['size'], 3.0)
            if best is None or cost < best[0]:
                best = (cost, c, yaw, n)
        if best is None and cand and self.home is not None and \
                self.plan_length(*self.home) is None:       # boxed in, not just far frontiers
            del self.black[mark:]                           # unreachable from here, not for good
            if self.rescues >= self.rescue_max:
                self._set('failed', '被困，脱不了身')
            elif not self._rescue(self.rescues + 1):
                self.rescues = self.rescue_max
            else:
                self.rescues += 1
            return
        if best is None:
            self._empty += 1
            if self._empty >= self.empty_rounds and not cand:
                self._empty = 0
                self.home_tries = 0
                self._set('returning', '没有可探索的区域了')
            time.sleep(1.0)
            return
        self._empty = 0
        self.rescues = 0                   # out of the pocket: only rescues in a row count
        _, c, yaw, n = best
        if not self.send('frontier', c['goal'][0], c['goal'][1], yaw, c['target'], n):
            time.sleep(1.0)

    def _reachable(self):
        """Can a path be planned from here: to the start or one of the nearest frontiers."""
        if self.home is not None and self.plan_length(*self.home) is not None:
            return True
        p = self.pose()
        if p is None or self.grid is None:
            return False
        cand = F.candidates(F.Grid.from_msg(self.grid), p[:2], self.home[:2], self.radius, self.clearance,
                            self.min_cells, self.black, self.black_r)
        return any(self.plan_length(c['goal'][0], c['goal'][1], F.face(c['goal'], c['target'], p)) is not None
                   for c in cand[:2])

    def _evidence(self, p):
        """Log what the planner's costmap and the map look like right around the robot."""
        out = []
        for name, m in (('costmap', self.costmap), ('map', self.grid)):
            if m is None:
                continue
            i = m.info
            d = np.asarray(m.data, np.int16).reshape(i.height, i.width)
            r = int((p[1] - i.origin.position.y) / i.resolution)
            c = int((p[0] - i.origin.position.x) / i.resolution)
            k = int(0.25 / i.resolution)
            win = d[max(0, r - k):r + k + 1, max(0, c - k):c + k + 1]
            if not win.size:
                continue
            here = int(d[r, c]) if 0 <= r < i.height and 0 <= c < i.width else None
            out.append(f'{name} here={here} unknown={int((win < 0).sum())} '
                       f'>=99={int((win >= 99).sum())} >=65={int((win >= 65).sum())} of {win.size}')
        self.get_logger().warn('around the robot (0.25 m): ' + '; '.join(out))

    def _escape_spot(self, p):
        """An open spot a short straight move away from which the start or a frontier can be planned to."""
        if self.grid is None:
            return None
        g = F.Grid.from_msg(self.grid)
        cand = F.candidates(g, p[:2], self.home[:2], self.radius, self.clearance, self.min_cells,
                            self.black, self.black_r)[:1]
        for s in F.escape_spots(g, p)[:6]:
            if self.plan_length(*self.home, start=s) is not None:
                return s
            for c in cand:
                if self.plan_length(c['goal'][0], c['goal'][1], F.face(c['goal'], c['target'], s),
                                    start=s) is not None:
                    return s
        return None

    def _rescue(self, n):
        """Get out of a spot the planner can't plan from: straight to a nearby open spot that has a way
        on, else back out along the breadcrumbs, at most n m (1..3), stopping every 0.3 m to see if a
        path can be planned again. True if it moved."""
        p = self.pose()
        if p is None or self.home is None:
            return False
        why = self.plan_why
        self._evidence(p)
        spot = self._escape_spot(p)
        if spot is not None:
            pts, skip = [spot], 0
        else:
            pts, skip = self.trail.back(p, min(max(n, 1), 3))
        if not pts:
            return False
        self.black.append((p[0], p[1]))                 # don't send it back into the same pocket
        status, msg = self.status, self.msg
        self.status, self.msg = status, '被困，脱困中'
        self.get_logger().warn(f'boxed in ({why}): ' + (
            f'moving to open spot ({spot[0]:.2f}, {spot[1]:.2f}), {math.hypot(spot[0] - p[0], spot[1] - p[1]):.2f} m'
            if spot is not None else f'backing out up to {len(pts)} breadcrumbs'))
        self.beep_pub.publish(UInt8(data=1))
        time.sleep(0.5)
        i = self._drive(pts, status, check=spot is None)
        if spot is None:
            self.trail.drop(skip + i if i else 0)
        if self.status == status:
            self.msg = msg
        self.get_logger().info(f'rescue: reached {i}/{len(pts)}')
        return i > 0

    def _drive(self, pts, status, check):
        """Straight holonomic moves through pts (map frame), no turning; with `check`, every 0.3 m it stops
        and ends early once a path can be planned. Returns how many points were reached."""
        p = self.pose()
        t0 = t_prog = time.monotonic()
        i, best, last = 0, math.inf, (p[0], p[1])
        try:
            while rclpy.ok() and i < len(pts) and self.status == status:
                self._drain()                   # stop / e-stop / hold / pause end it
                p = self.pose()
                now = time.monotonic()
                if p is None or self.status != status or now - t0 > 40.0 or now - t_prog > 6.0:
                    break
                d = math.hypot(pts[i][0] - p[0], pts[i][1] - p[1])
                if d < 0.06:
                    i, best, t_prog = i + 1, math.inf, now
                    if check and math.hypot(p[0] - last[0], p[1] - last[1]) >= 0.3 and i < len(pts):
                        self.vel_pub.publish(Twist())
                        last = (p[0], p[1])
                        time.sleep(0.5)                 # let the costmap catch up
                        if self._reachable():
                            break
                        t0 = t_prog = time.monotonic()  # the planning time is not driving time
                    continue
                if d < best - 0.02:
                    best, t_prog = d, now
                vx, vy = F.base_vel(p, pts[i], self.rescue_speed)
                t = Twist()
                t.linear.x, t.linear.y = vx, vy
                self.vel_pub.publish(t)
                time.sleep(0.1)
        finally:
            self.vel_pub.publish(Twist())
        return i

    # ---- state ----
    def _publish(self):
        g = self.goal
        d = {'status': self.status, 'msg': self.msg, 'elapsed': round(self.elapsed()),
             'limit_s': round(max(0.0, self.minutes) * 60), 'radius': self.radius, 'frontiers': self.n_frontiers,
             'visited': self.visited, 'save_req': self.save_req,
             'goal': None if g is None else {'x': round(g['x'], 2), 'y': round(g['y'], 2),
                                              'yaw': round(g['yaw'], 2), 'kind': g['kind']},
             'home': None if self.home is None else [round(v, 3) for v in self.home]}
        self.state_pub.publish(String(data=json.dumps(d, ensure_ascii=False)))


def main():
    rclpy.init()
    n = Explorer()
    ex = rclpy.executors.MultiThreadedExecutor(num_threads=3)
    ex.add_node(n)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:
            n.cancel()
        except Exception:  # noqa: BLE001
            pass
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
