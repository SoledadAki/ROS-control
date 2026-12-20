"""XFeat local features for RTAB-Map.

    in : c21/slam/rgbd_image     (rtabmap_msgs/RGBDImage from rgbd_sync)
    out: c21/slam/rgbd_image_xf  (same, with key_points + descriptors filled in)

rtabmap uses features that come with the image instead of extracting its own (ORB), so the whole
database is XFeat (64 float). Descriptor kinds must never mix in one database: if the model does
not load the node relays the images untouched for the whole session (rtabmap then does ORB), and
a frame that fails later is dropped rather than relayed bare. A frame with no keypoint at all
(blank wall, darkness) gets one dummy feature so rtabmap still does not fall back to ORB.
"""
import time

import cv2
import numpy as np
import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import QoSProfile
from rtabmap_msgs.msg import KeyPoint, RGBDImage

from c21_slam.xfeat import XFeat, compress_mat

DUMMY = np.full((1, 64), 0.125, np.float32)     # unit vector, matches nothing real


def decode_rgb(msg):
    if msg.rgb.data:
        im = msg.rgb
        ch = im.step // im.width                     # 8-bit mono / rgb / rgba
        a = np.frombuffer(bytes(im.data), np.uint8).reshape(im.height, im.step)[:, :im.width * ch]
        return a.reshape(im.height, im.width, ch)[:, :, :3] if ch > 1 else a
    if msg.rgb_compressed.data:
        return cv2.imdecode(np.frombuffer(bytes(msg.rgb_compressed.data), np.uint8), cv2.IMREAD_COLOR)
    return None


class XFeatFeatures(Node):
    def __init__(self):
        super().__init__('c21_xfeat')
        dp = self.declare_parameter
        model = dp('model', '').value
        top_k = dp('top_k', 500).value
        threshold = dp('threshold', 0.05).value
        threads = dp('threads', 2).value
        self.min_period = 1.0 / max(dp('max_rate', 3.0).value, 0.1)
        try:
            self.xf = XFeat(model, top_k, threshold, threads)
            self.xf.detect(np.zeros((240, 320), np.uint8))
            self.get_logger().info(f'XFeat {self.xf.W}x{self.xf.H} top_k {top_k}: {model}')
        except Exception as e:        # noqa: BLE001
            self.xf = None
            self.get_logger().error(f'XFeat model not usable ({e}); relaying images, rtabmap uses ORB')
        self.last = 0.0
        self.n = self.n_drop = 0
        self.ms = 0.0
        self.kp = 0.0
        self.pub = self.create_publisher(RGBDImage, 'c21/slam/rgbd_image_xf', QoSProfile(depth=5))
        self.create_subscription(RGBDImage, 'c21/slam/rgbd_image', self._on_image, QoSProfile(depth=1))
        self.create_timer(10.0, self._report)

    def _on_image(self, msg):
        if self.xf is None:
            self.pub.publish(msg)
            return
        now = time.monotonic()
        if now - self.last < self.min_period:
            return
        self.last = now
        try:
            img = decode_rgb(msg)
            if img is None:
                raise ValueError('no colour image')
            pts, scores, desc = self.xf.detect(img)
        except Exception as e:        # noqa: BLE001
            self.n_drop += 1
            self.get_logger().warn(f'frame dropped: {e}', throttle_duration_sec=5.0)
            return
        if not len(pts):
            h, w = img.shape[:2]
            pts, scores, desc = np.array([[w / 2, h / 2]], np.float32), np.array([1e-3], np.float32), DUMMY
        msg.key_points = [KeyPoint(size=8.0, angle=-1.0, response=float(s), octave=0, class_id=-1)
                          for s in scores]
        for k, (x, y) in zip(msg.key_points, pts):
            k.pt.x, k.pt.y = float(x), float(y)
        msg.points = []
        msg.descriptors = compress_mat(desc)
        self.pub.publish(msg)
        self.n += 1
        self.ms = 0.9 * self.ms + 0.1 * (time.monotonic() - now) * 1000
        self.kp = 0.9 * self.kp + 0.1 * len(pts)

    def _report(self):
        if self.xf is not None:
            self.get_logger().info(f'{self.n} frames, ~{self.kp:.0f} kp, {self.ms:.0f} ms, {self.n_drop} dropped')


def main():
    rclpy.init()
    n = XFeatFeatures()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
