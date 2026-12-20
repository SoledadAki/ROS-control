"""RTAB-Map front end: one colour+depth pair per tick, registered, people cut out.

    in : camera/color/image_raw, camera/color/camera_info, camera/depth/image_raw,
         camera/depth/camera_info, scan, TF (camera frames, base_footprint, scan frame)
    out: c21/slam/rgb, c21/slam/depth (16UC1 mm, in the colour frame), c21/slam/camera_info
         (all three with the colour stamp, for rgbd_sync with exact sync), c21/slam/scan

The Gemini's hardware depth->colour alignment is off (it would crop the near floor that
depth_obstacles needs), so depth is registered here in software at a reduced size. People seen
by YOLO on the host (c21-yolo) are removed from the depth and, around where they stand, from the
scan, so passers-by do not end up as walls. Without the detector it runs on unmasked.
"""
import time
import threading

import cv2
import numpy as np
import rclpy
import rclpy.executors
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.node import Node
from rclpy.qos import QoSProfile, qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from c21_behaviors.vision_follow import DetectorClient, quat_matrix
from c21_slam.rgbd_tools import filter_scan, mask_people, person_point, register_depth, scale_k


class RgbdPrep(Node):
    def __init__(self):
        super().__init__('c21_rgbd_prep')
        dp = self.declare_parameter
        self.base_frame = dp('base_frame', 'base_footprint').value
        self.width = dp('width', 320).value
        self.rate = dp('rate', 5.0).value
        self.max_range = dp('max_range', 4.0).value
        self.stride = dp('depth_stride', 2).value
        self.mask = dp('mask_people', True).value
        self.min_conf = dp('min_conf', 0.4).value
        self.band = dp('person_band', 0.5).value
        self.person_radius = dp('person_radius', 0.45).value
        self.person_keep = dp('person_keep_s', 0.6).value
        self.self_range = dp('self_range', 0.15).value
        host = dp('detector_host', '127.0.0.1').value
        port = dp('detector_port', 5577).value
        self.det = DetectorClient(host, port) if self.mask else None

        self.buf = Buffer()
        TransformListener(self.buf, self)
        self.kc = self.kd = None
        self.depth = None
        self.last = 0.0
        self.people = []                 # [(stamp_s, xyz in base frame)]
        self.lock = threading.Lock()
        self.n_out = self.n_people = 0
        self.det_ms = 0.0

        img_cb = MutuallyExclusiveCallbackGroup()
        self.create_subscription(Image, 'camera/color/image_raw', self._on_color, qos_profile_sensor_data,
                                 callback_group=img_cb)
        self.create_subscription(Image, 'camera/depth/image_raw', self._on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, 'camera/color/camera_info', self._on_kc, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, 'camera/depth/camera_info', self._on_kd, qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)
        self.rgb_pub = self.create_publisher(Image, 'c21/slam/rgb', 5)
        self.depth_pub = self.create_publisher(Image, 'c21/slam/depth', 5)
        self.info_pub = self.create_publisher(CameraInfo, 'c21/slam/camera_info', 5)
        self.scan_pub = self.create_publisher(LaserScan, 'c21/slam/scan', QoSProfile(depth=10))  # rtabmap subscribes reliable
        self.create_timer(10.0, self._report)

    def _on_kc(self, msg):
        self.kc = msg

    def _on_kd(self, msg):
        self.kd = np.array(msg.k, dtype=np.float64).reshape(3, 3)

    def _on_depth(self, msg):
        self.depth = msg

    def _tf(self, target, source, stamp):
        for t in (stamp, Time()):
            try:
                tf = self.buf.lookup_transform(target, source, t)
                tr = tf.transform.translation
                return quat_matrix(tf.transform.rotation), np.array([tr.x, tr.y, tr.z])
            except TransformException:
                continue
        return None

    def _on_color(self, cm):
        now = time.monotonic()
        dm = self.depth
        if now - self.last < 1.0 / self.rate or dm is None or self.kc is None or self.kd is None:
            return
        cd = self._tf(cm.header.frame_id, dm.header.frame_id, Time.from_msg(dm.header.stamp))
        if cd is None:
            return
        self.last = now
        img = np.frombuffer(cm.data, np.uint8).reshape(cm.height, cm.width, 3)
        if cm.encoding == 'bgr8':
            img = img[:, :, ::-1]
        h = int(round(cm.height * self.width / cm.width))
        s = self.width / cm.width
        kc = scale_k(self.kc.k, s, h / cm.height)
        d = np.frombuffer(dm.data, np.uint16).reshape(dm.height, dm.width).astype(np.float32) * 1e-3
        depth = register_depth(d, self.kd, kc, cd[0], cd[1], (h, self.width), self.max_range, self.stride)

        if self.det is not None:
            t0 = time.monotonic()
            out = self.det.detect(img)
            self.det_ms = (time.monotonic() - t0) * 1e3
            boxes = [[c * s for c in b[:4]] for b in (out or {}).get('boxes', []) if b[4] >= self.min_conf]
            found = mask_people(depth, boxes, band=self.band)
            base = self._tf(self.base_frame, cm.header.frame_id, Time.from_msg(cm.header.stamp))
            if base is not None:
                st = now
                with self.lock:
                    self.people = [p for p in self.people if st - p[0] < self.person_keep]
                    self.people += [(st, base[0] @ person_point(u, z, kc) + base[1]) for u, z in found]
                self.n_people += len(found)

        rgb = cv2.resize(np.ascontiguousarray(img), (self.width, h), interpolation=cv2.INTER_AREA)
        hdr = cm.header
        m = Image(header=hdr, height=h, width=self.width, encoding='rgb8', step=self.width * 3)
        m.data = rgb.tobytes()
        dmsg = Image(header=hdr, height=h, width=self.width, encoding='16UC1', step=self.width * 2)
        dmsg.data = np.clip(depth * 1000.0, 0, 65535).astype(np.uint16).tobytes()
        info = CameraInfo(header=hdr, height=h, width=self.width, distortion_model='plumb_bob')
        info.d = [0.0] * 5
        info.k = kc.ravel().tolist()
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [kc[0, 0], 0.0, kc[0, 2], 0.0, 0.0, kc[1, 1], kc[1, 2], 0.0, 0.0, 0.0, 1.0, 0.0]
        self.rgb_pub.publish(m)
        self.depth_pub.publish(dmsg)
        self.info_pub.publish(info)
        self.n_out += 1

    def _on_scan(self, msg):
        now = time.monotonic()
        with self.lock:
            people = [p[1] for p in self.people if now - p[0] < self.person_keep]
        xy = []
        if people:
            sb = self._tf(msg.header.frame_id, self.base_frame, Time())
            if sb is not None:
                xy = [tuple((sb[0] @ p + sb[1])[:2]) for p in people]
        out = LaserScan(header=msg.header, angle_min=msg.angle_min, angle_max=msg.angle_max,
                        angle_increment=msg.angle_increment, time_increment=msg.time_increment,
                        scan_time=msg.scan_time, range_min=msg.range_min, range_max=msg.range_max,
                        intensities=msg.intensities)
        out.ranges = filter_scan(msg.ranges, msg.angle_min, msg.angle_increment, xy,
                                 self.person_radius, self.self_range).tolist()
        self.scan_pub.publish(out)

    def _report(self):
        self.get_logger().info(f'{self.n_out / 10.0:.1f} Hz out, {self.n_people} people masked, '
                               f'yolo {self.det_ms:.0f} ms')
        self.n_out = self.n_people = 0


def main():
    rclpy.init()
    node = RgbdPrep()
    ex = rclpy.executors.MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        if node.det is not None:
            node.det.close()
        node.destroy_node()
        rclpy.try_shutdown()
