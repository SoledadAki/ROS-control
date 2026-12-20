"""XFeat (CVPR 2024) keypoints + descriptors on the CPU with OpenCV DNN.

The backbone is exported once on the host (tools/export_xfeat.py); everything around it, the
input normalisation and XFeat.detectAndCompute's post-processing (heatmap, NMS, scores, top-k,
bicubic descriptor sampling), is re-done here in numpy so the result matches the reference.
"""
import struct
import zlib

import cv2
import numpy as np

CV_32F = 5


def space_to_depth8(g):
    """(H, W) -> (64, H/8, W/8), channel i*8+j = pixel (8y+i, 8x+j) (XFeatModel._unfold2d)."""
    h, w = g.shape
    return g.reshape(h // 8, 8, w // 8, 8).transpose(1, 3, 0, 2).reshape(64, h // 8, w // 8)


def kpts_heatmap(logits):
    """(65, h, w) logits -> (8h, 8w) keypoint heatmap (softmax, dustbin dropped)."""
    e = np.exp(logits - logits.max(0, keepdims=True))
    s = (e / e.sum(0, keepdims=True))[:64]
    _, h, w = s.shape
    return s.reshape(8, 8, h, w).transpose(2, 0, 3, 1).reshape(h * 8, w * 8)


def nms(heat, threshold=0.05, k=5):
    """Local maxima above threshold -> (N, 2) float (x, y), row-major order."""
    dil = cv2.dilate(heat, np.ones((k, k), np.uint8))
    ys, xs = np.nonzero((heat == dil) & (heat > threshold))
    return np.stack([xs, ys], 1).astype(np.float32)


def _src(p, size, n):
    """grid_sample(align_corners=False) source coordinate of pixel p of an image `size` wide
    in a map n wide, with XFeat's normgrid 2p/(size-1)-1."""
    return p / (size - 1) * n - 0.5


def _taps(m, iy, ix):
    """m (C, h, w) at integer taps (N, T), zero outside -> (C, N, T)."""
    c, h, w = m.shape
    ok = (iy >= 0) & (iy < h) & (ix >= 0) & (ix < w)
    v = m[:, np.clip(iy, 0, h - 1), np.clip(ix, 0, w - 1)]
    return v * ok


def sample_nearest(m, pts, H, W):
    c, h, w = m.shape
    ix = np.rint(_src(pts[:, 0], W, w)).astype(np.int64)
    iy = np.rint(_src(pts[:, 1], H, h)).astype(np.int64)
    return _taps(m, iy[:, None], ix[:, None])[:, :, 0].T


def sample_bilinear(m, pts, H, W):
    c, h, w = m.shape
    x, y = _src(pts[:, 0], W, w), _src(pts[:, 1], H, h)
    x0, y0 = np.floor(x), np.floor(y)
    tx, ty = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.astype(np.int64)[:, None], y0.astype(np.int64)[:, None]
    iy = np.concatenate([y0, y0, y0 + 1, y0 + 1], 1)
    ix = np.concatenate([x0, x0 + 1, x0, x0 + 1], 1)
    wt = np.concatenate([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
    return (_taps(m, iy, ix) * wt).sum(-1).T


def _cubic(t, A=-0.75):
    """PyTorch's bicubic weights for the 4 taps at offsets -1, 0, 1, 2; t (N,) -> (N, 4)."""
    def near(x):
        return ((A + 2) * x - (A + 3)) * x * x + 1

    def far(x):
        return ((A * x - 5 * A) * x + 8 * A) * x - 4 * A
    return np.stack([far(t + 1), near(t), near(1 - t), far(2 - t)], 1)


def sample_bicubic(m, pts, H, W):
    c, h, w = m.shape
    x, y = _src(pts[:, 0], W, w), _src(pts[:, 1], H, h)
    x0, y0 = np.floor(x), np.floor(y)
    wx, wy = _cubic(x - x0), _cubic(y - y0)                       # (N, 4)
    off = np.arange(-1, 3)
    ix = (x0.astype(np.int64)[:, None] + off)[:, None, :]          # (N, 1, 4)
    iy = (y0.astype(np.int64)[:, None] + off)[:, :, None]          # (N, 4, 1)
    n = len(pts)
    v = _taps(m, np.broadcast_to(iy, (n, 4, 4)).reshape(n, 16), np.broadcast_to(ix, (n, 4, 4)).reshape(n, 16))
    wt = (wy[:, :, None] * wx[:, None, :]).reshape(n, 16)
    return (v * wt).sum(-1).T


def l2n(a, axis):
    return a / np.maximum(np.linalg.norm(a, axis=axis, keepdims=True), 1e-12)


def preprocess(bgr, W, H):
    """Colour or grey image -> instance-normalised grey (H, W) float32."""
    g = bgr.astype(np.float32)
    if g.ndim == 3:
        g = g.mean(2)
    if g.shape != (H, W):
        g = cv2.resize(g, (W, H), interpolation=cv2.INTER_LINEAR)
    return ((g - g.mean()) / np.sqrt(g.var() + 1e-5)).astype(np.float32)


def postprocess(feats, logits, heat, H, W, top_k=500, threshold=0.05):
    """Network outputs (no batch dim) -> keypoints (N, 2) in the net input, scores (N,), desc (N, 64)."""
    feats = l2n(feats, 0)
    kh = kpts_heatmap(logits)
    pts = nms(kh, threshold)
    if not len(pts):
        return pts, np.zeros(0, np.float32), np.zeros((0, 64), np.float32)
    scores = sample_nearest(kh[None], pts, H, W)[:, 0] * sample_bilinear(heat, pts, H, W)[:, 0]
    order = np.argsort(-scores, kind='stable')[:top_k]
    pts, scores = pts[order], scores[order]
    keep = scores > 0
    pts, scores = pts[keep], scores[keep]
    desc = l2n(sample_bicubic(feats, pts, H, W), 1)
    return pts, scores.astype(np.float32), desc.astype(np.float32)


class XFeat:
    def __init__(self, model, top_k=500, threshold=0.05, threads=0):
        self.net = cv2.dnn.readNetFromONNX(model)
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)
        if threads:
            cv2.setNumThreads(threads)
        # input size is fixed at export: read it off the file name  xfeat_<W>x<H>.onnx
        w, h = model.rsplit('_', 1)[1].split('.')[0].split('x')
        self.W, self.H = int(w), int(h)
        self.top_k, self.threshold = top_k, threshold

    def run(self, g):
        """Normalised grey (H, W) -> raw outputs (feats, logits, heat) without batch dim."""
        self.net.setInput(g[None, None], 'x')
        self.net.setInput(np.ascontiguousarray(space_to_depth8(g)[None]), 'u')
        f, k, h = self.net.forward(['feats', 'kpts', 'heat'])
        return f[0], k[0], h[0]

    def detect(self, img):
        """Image (any size) -> keypoints (N, 2) in its pixels, scores (N,), descriptors (N, 64) float32."""
        g = preprocess(img, self.W, self.H)
        pts, scores, desc = postprocess(*self.run(g), self.H, self.W, self.top_k, self.threshold)
        pts = pts * np.array([img.shape[1] / self.W, img.shape[0] / self.H], np.float32)
        return pts, scores, desc


def compress_mat(a):
    """rtabmap::compressData2: zlib(raw) + int32 rows, cols, cv type."""
    a = np.ascontiguousarray(a, np.float32)
    return zlib.compress(a.tobytes()) + struct.pack('<iii', a.shape[0], a.shape[1], CV_32F)


def uncompress_mat(b):
    rows, cols, t = struct.unpack('<iii', b[-12:])
    assert t == CV_32F
    return np.frombuffer(zlib.decompress(b[:-12]), np.float32).reshape(rows, cols)
